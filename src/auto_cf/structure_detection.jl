@enum LoopKind While For
@enum AdvancedCF None Break Return
@enum TracingState No Untyped Upgraded Yes
@enum IfKind_ Common Synthetic Top

#Structure to track early return & break state: used to add signals in the generated MLIR
mutable struct ACF
    current::AdvancedCF
    down_break::Bool
    down_return::Bool

    ACF() = begin
        new(None, false, false)
    end
end

Base.show(io::IO, t::ACF) = begin
    (cur, color) = if t.current == Break
        ("B", "32")
    elseif t.current == Return
        ("R", "33")
    elseif t.current == None
        ("N", "36")
    end
    print(io, "\e[$(color)m$cur\e[m")
    t.down_break && print(io, "\e[32mb\e[m")
    t.down_return && print(io, "\e[33mr\e[m")
end

contains_return(acf::ACF) = acf.current == Return || acf.down_return

# `IfKind` tracks for each traced if, if it is from the source code, created to support early return & break.
struct IfKind
    k::IfKind_
end

Base.show(io::IO, t::IfKind) = begin
    (cur, color) = if t.k == Common
        ("C", "34")
    elseif t.k == Synthetic
        ("S", "35")
    elseif t.k == Top
        ("T", "32")
    end
    print(io, "\e[$(color)m$cur\e[m")
end

#Static information about the structured loops (for & while) retrieved from lowered `CodeInfo`
mutable struct LoopStructure
    kind::LoopKind
    header_bb::Int
    latch_bb::Int
    terminal_bb::Int
    advanced_cf::ACF
    body_bbs::Set{Int}
end

#Static information about the structured if, some blocks can be reused by several structures
mutable struct IfStructure
    header_bb::Int
    terminal_bb::Int
    true_acf::ACF
    false_acf::ACF
    true_bbs::Set{Int}
    false_bbs::Set{Int}
    owned_true_bbs::Set{Int}
    owned_false_bbs::Set{Int}
    if_kind::IfKind
    meta::Dict{Symbol,Any}
end

Base.in(bb::Int, is::IfStructure) = bb in is.true_bbs || bb in is.false_bbs
Base.in(bb::Int, is::LoopStructure) = bb in is.body_bbs

function in_except_terminal(bb::Int, is::IfStructure)
    return bb in is.true_bbs || bb in is.false_bbs || bb == is.header_bb
end
function in_except_terminal(bb::Int, is::LoopStructure)
    return bb in is.body_bbs || bb == is.header_bb || bb == is.latch_bb
end

#Avoid JETLS lint warning
in_except_terminal(::Int, _) = false

CFStructure = Union{IfStructure,LoopStructure}

#Tree structure to represent the structured control-flow of the program
@kwdef mutable struct Tree
    node::Union{Nothing,Base.uniontypes(CFStructure)...} = nothing
    traced::TracingState = Untyped
    children::Vector{Tree} = Tree[]
    parent::Ref{Tree} = Ref{Tree}()
end

Base.isempty(tree::Tree) = isnothing(tree.node) && length(tree.children) == 0

function Base.show(io::IO, t::Tree)
    show_fancy(io::IO, t::Tree, depth::Int) = begin
        space = repeat(' ', depth * 4)
        p = if t.traced == Yes
            ("T", "34")
        elseif t.traced == Upgraded
            ("U", "33")
        else
            ("N", "35")
        end
        if isnothing(t.node)
            Base.println(t.node)
        else
            Base.println(
                io, space, t.traced != Untyped ? "\e[$(p[2])m[$(p[1])]\e[m" : "", t.node
            )
        end
        for child in t.children
            show_fancy(io, child, depth + 1)
        end
    end

    return show_fancy(io, t, 0)
end

function in_branch(tree::Tree, bb::Int)
    while !isnothing(tree.node)
        if tree.traced == Upgraded || tree.traced == Yes
            in_except_terminal(bb, tree.node) && return true
        end
        tree = tree.parent[]
    end
    return false
end

function bb_useable_by_child_struct(s::LoopStructure, bb)
    return s.body_bbs
end

function bb_useable_by_child_struct(s::IfStructure, bb)
    set = if bb in s.true_bbs
        s.true_bbs
    else
        s.false_bbs
    end
    return push!(copy(set), s.terminal_bb)
end

function is_for_last_body_block(node, bb)::Bool
    isnothing(node) && return false
    node isa LoopStructure || return false
    node.kind == For || return false
    return max(node.body_bbs...) == bb
end

function is_a_loop(tree::Tree, cfg::CC.CFG, currbb::Int)::Union{Nothing,LoopStructure}
    length(cfg.blocks[currbb].succs) == 2 || return nothing
    bb_body_first = min(cfg.blocks[currbb].succs...)
    can_be_for = max(cfg.blocks[bb_body_first].preds...) > bb_body_first

    last_bb_to_currbb = max(cfg.blocks[currbb].preds...)
    node = tree.node
    valid_last_bb = if isnothing(node)
        true
    else
        max(bb_useable_by_child_struct(node, currbb)...) >= last_bb_to_currbb
    end

    can_be_while =
        !is_for_last_body_block(tree.node, currbb) &&
        last_bb_to_currbb > currbb &&
        valid_last_bb
    #detect cycle in the cfg
    if can_be_for || can_be_while
        bb_end = max(cfg.blocks[currbb].succs...)
        latch = max(cfg.blocks[bb_body_first].preds...)
        bb_body_last = cfg.blocks[latch].preds
        #the latch is present only in for loop: detect if the final body block can go between the latch and the end block
        if length(bb_body_last) == 1 && bb_end == max(cfg.blocks[bb_body_last[1]].succs...)
            can_be_for && return LoopStructure(
                For, currbb, latch, bb_end, ACF(), Set(bb_body_first:bb_body_last[1])
            )
        else
            bb_body_max = max(cfg.blocks[currbb].preds...)
            can_be_while && return LoopStructure(
                While, currbb, 0, bb_end, ACF(), Set(bb_body_first:bb_body_max)
            )
        end
    end
    return nothing
end

function bb_owned_branch(domtree, bb::Int)::Set{Int}
    bbs = Set(bb)
    for c in domtree[bb].children
        bbs = union(bbs, bb_owned_branch(domtree, c))
    end
    return bbs
end

function nearest_loop_ancestor_header_terminator(tree::Tree)
    tree = tree
    while !isnothing(tree.node)
        node = tree.node
        if node isa LoopStructure
            return (node.header_bb, node.terminal_bb)
        end
        tree = tree.parent[]
    end
    return (0, 0)
end

struct AdvCfPos
    break_bb::Int
    return_bb::Int
end

function is_a_advanced_cf_node(acp::AdvCfPos, bb)
    acp.break_bb == bb && return Break
    acp.return_bb == bb && return Return
    return None
end

function bb_branch!(
    cfg, bb::Int, t_bb::Int, acp::AdvCfPos, pending_acf_stack::Vector{Tuple{Int,ACF}}
)::Tuple{Set{Int},ACF}
    bbs = Set{Int}()
    work = [bb]
    #@error "tet" t_bb
    while !isempty(work)
        c_bb = pop!(work)
        c_acf = is_a_advanced_cf_node(acp, c_bb)
        c_acf != None && continue
        (c_bb in bbs || c_bb == t_bb) && continue
        push!(bbs, c_bb)
        for s in cfg.blocks[c_bb].succs
            push!(work, s)
        end
    end

    acf = ACF()
    if isempty(bbs)
        return (bbs, acf)
    end
    #Debugger.@bp
    last_bb = max(bbs...)
    dest_bb = only(cfg.blocks[last_bb].succs)
    dest_acf = t_bb == acp.return_bb ? None : is_a_advanced_cf_node(acp, dest_bb)
    acf.current = dest_acf
    if dest_acf != None
        push!(pending_acf_stack, (last_bb, acf))
    end
    return (bbs, acf)
end

#Thanks to `normalize_exit!`, the last block is always the only return block of the function
function advanced_cf(tree::Tree, cfg::CC.CFG)::AdvCfPos
    (_, break_bb) = nearest_loop_ancestor_header_terminator(tree)
    return AdvCfPos(break_bb, length(cfg.blocks))
end

function is_an_if!(
    tree::Tree, cfg::CC.CFG, currbb::Int, pending_acf_stack::Vector{Tuple{Int,ACF}}
)::Union{Nothing,IfStructure}
    length(cfg.blocks[currbb].succs) == 2 || return nothing
    #compute dominance analysis only when needed
    #TODO: readd domtrees cache
    domtree = CC.construct_domtree(cfg).nodes
    postdomtree = CC.construct_postdomtree(cfg).nodes

    bb = cfg.blocks[currbb]
    succs::Vector{Int64} = bb.succs
    #CodeInfo GotoIfNot.dest is a stmt
    (first_true_bb, first_false_bb) = (succs[2], succs[1])
    last_child = last(domtree[currbb].children)
    is_diamond = currbb in postdomtree[last_child].children
    final_bb = if is_diamond
        last_child
    else
        if_final_bb = nothing
        for (final_bb, nodes) in enumerate(postdomtree)
            if currbb in nodes.children
                if_final_bb = final_bb
                break
            end
        end
        @assert !isnothing(if_final_bb)
        if_final_bb
    end

    if !isnothing(tree.node)
        #Final_bb can be outside the range of current structure bb
        body_parent_bbs = bb_useable_by_child_struct(
            tree.node::Union{LoopStructure,IfStructure}, currbb
        )
        if !(final_bb in body_parent_bbs)
            last_bb = max(body_parent_bbs...)
            last_bb > currbb || return nothing
            @error "fix final_bb" final_bb last_bb
            final_bb = last_bb
        end
    end

    acfpos = advanced_cf(tree, cfg)
    true_bbs, true_acf = bb_branch!(cfg, first_true_bb, final_bb, acfpos, pending_acf_stack)
    false_bbs, false_acf = bb_branch!(
        cfg, first_false_bb, final_bb, acfpos, pending_acf_stack
    )
    all_owned = bb_owned_branch(domtree, currbb)
    true_owned_bbs = intersect(bb_owned_branch(domtree, first_true_bb), all_owned, true_bbs)
    false_owned_bbs = intersect(
        bb_owned_branch(domtree, first_false_bb), all_owned, false_bbs
    )
    return IfStructure(
        currbb,
        final_bb,
        true_acf,
        false_acf,
        true_bbs,
        false_bbs,
        true_owned_bbs,
        false_owned_bbs,
        IfKind(Common),
        Dict{Symbol,Any}(),
    )
end

function add_tree!(parent::Ref{Tree}, tl::CFStructure)
    t = Tree(tl, Untyped, [], Ref{Tree}(parent[]))
    push!(parent[].children, t)
    return parent[] = t
end

function is_terminal_bb(tree::Tree, bb)
    node = tree.node
    isnothing(node) && return false
    return node.terminal_bb == bb
end
#Several TCF can end in the same bb
function up_tree!(tree::Ref{Tree}, bb::Int)
    while is_terminal_bb(tree[], bb)
        tree[] = tree[].parent[]
    end
    return nothing
end

function down_tree!(tree::Ref{Tree}, bb)
    for child in tree[].children
        if child.node.header_bb == bb
            tree[] = child
            break
        end
    end
    return nothing
end

function add_cf!(
    tree::Ref{Tree}, cfg::CC.CFG, currbb, pending_acf_stack::Vector{Tuple{Int,ACF}}
)
    tl = is_a_loop(tree[], cfg, currbb)
    if tl !== nothing
        add_tree!(tree, tl)
        return true
    end

    tl = is_an_if!(tree[], cfg, currbb, pending_acf_stack)
    if tl !== nothing
        add_tree!(tree, tl)
        return true
    end
    return false
end

function acf_propagation!(tree::Tree)
    for child in tree.children
        acf_propagation!(child)
    end
    (; parent, node) = tree
    isnothing(node) && return nothing
    parent = parent[].node
    isnothing(parent) && return nothing
    bre = false
    ret = false
    if node isa IfStructure
        (tacf, facf) = (node.true_acf, node.false_acf)
        (tacf.current == Break || facf.current == Break) && (bre = true)
        (tacf.down_break || facf.down_break) && (bre = true)
        (tacf.current == Return || facf.current == Return) && (ret = true)
        (tacf.down_return || facf.down_return) && (ret = true)

    elseif node isa LoopStructure
        (node.advanced_cf.current == Return || node.advanced_cf.down_return) && (ret = true)
    end

    acf = if parent isa IfStructure
        if node.header_bb in parent.true_bbs
            parent.true_acf
        else
            parent.false_acf
        end
    elseif parent isa LoopStructure
        parent.advanced_cf
    end

    acf.down_break = bre
    return acf.down_return = ret
end

function control_flow_extraction(cfg::CC.CFG)
    tree = Ref{Tree}(Tree())
    stack = Tuple{Int,Tree}[(1, tree[])]
    seen = Set{Int}()
    pending_acf_stack = Vector{Tuple{Int,ACF}}()
    while !isempty(stack)
        currbb, new_tree = pop!(stack)
        tree[] = new_tree
        if currbb in seen
            continue
        else
            push!(seen, currbb)
        end

        if add_cf!(tree, cfg, currbb, pending_acf_stack)
            node = tree[].node::Union{IfStructure,LoopStructure}
            push!(stack, (node.terminal_bb, tree[].parent[]))

            if node isa LoopStructure
                isempty(node.body_bbs) || push!(stack, (min(node.body_bbs...), tree[]))
            elseif node isa IfStructure
                isempty(node.false_bbs) || push!(stack, (min(node.false_bbs...), tree[]))
                isempty(node.true_bbs) || push!(stack, (min(node.true_bbs...), tree[]))
            end
        else
            up_tree!(tree, currbb + 1)
            length(cfg.blocks) == currbb || push!(stack, (currbb + 1, tree[]))
        end
    end
    seen_acf = Set{Int}()
    for (bb, acf) in pending_acf_stack
        if bb in seen_acf
            #Each bb can have only one ACF: walk to get the structure the more deep in the structured control-flow
            acf.current = None

        else
            push!(seen_acf, bb)
        end
    end
    return tree[]
end
