# The programs `basics.jl` and `cf_emission.jl` test.

# --- 1. diamond -------------------------------------------------------------------------
function diamond(x, y)
    if x > 0
        z = y * 2
    else
        z = y - 1
    end
    return z + x
end
# --- 2. early return ---------------------------------------------------------------------
function early(x, y)
    if x > 3
        return y + 3
    end
    y = y * 3
    return y - x
end
# --- 3. in-place array mutation in one arm -----------------------------------------------
function inplace(a, c)
    if c > 0
        a .= a .+ 1
    end
    return sum(a)
end
# --- 4. for over traced range with a carried number --------------------------------------
function acc(x, N)
    s = x
    for i in 1:N
        s = s + i
    end
    return s
end
# --- 5. host literal initial value (promotion) -------------------------------------------
function acc_lit(x, N)
    s = 0.0
    k = 0
    for i in 1:N
        s = s + x
        k += 1
    end
    return s + k
end
# --- 6. the 9.1 prototype function: loop + nested diamond + constants + Ref alias + two carries
function proto(A, N, t)
    r = Ref(A)
    a = t
    b = t * 2
    for i in 1:N
        if a > b
            a = a - 3.0
            b = b + 1.0
            r[] .= r[] .+ 1.0
        else
            b = b - 1.0
            a = a + 3.0
            r[] .= r[] .* 2.0
        end
    end
    return sum(A) + a - b
end
function proto_ref(A, N, t)
    A = copy(A)
    a = t
    b = t * 2
    for i in 1:N
        if a > b
            a -= 3.0
            b += 1.0
            A .+= 1.0
        else
            b -= 1.0
            a += 3.0
            A .*= 2.0
        end
    end
    return sum(A) + a - b
end
# --- 7. callee with a traced branch, called from a loop ----------------------------------
relu(x) = x > 0 ? x : zero(x)
function callee_loop(x, N)
    s = x
    for i in 1:N
        s = relu(s - i)
    end
    return s
end
# --- traced while, break, return inside loops ------------------------------------------
function w_simple(x)
    while x < 5
        x = x + 1
    end
    return x
end
function w_count(x, tol)      # host counter promoted, condition re-evaluated with it
    n = 0
    while x > tol
        x = x / 2
        n += 1
    end
    return x + n
end
function w_condeffect(x, n)   # condition with a side effect on loop state
    while (x += 1; n > 0)
        n -= 1
    end
    return x
end
function f_break(x, N)
    for i in 1:N
        x > 10 && break
        x = x + i
    end
    return x
end
function w_break(x)
    k = 0
    while x < 100
        x = x * 2
        k += 1
        k >= 3 && break
    end
    return x + k
end
function basic_return4(x)
    while x < 5
        x += 1
        if x == 2
            return x + 3
        else
            x *= 3
        end
        x -= 1
    end
    x *= 2
    return x
end
function f_return(x, N)
    for i in 1:N
        if x > 6
            return -x
        end
        x = x + i
    end
    return x * 2
end
function w_nested(x, N)
    s = zero(x)
    for i in 1:N
        y = x
        while y > 1
            y = y / 2
            s = s + 1
        end
        x = x + 1
    end
    return s
end
# --- negatives ---------------------------------------------------------------------------
function neg_alias(A, N)
    a = A
    b = A
    for i in 1:N
        a = b = copy(A)
    end
    a .+= 1
    return sum(b)
end
function neg_repr(x, N)
    s = nothing
    for i in 1:N
        s = x
    end
    return s === nothing ? x : s + 1
end
function neg_merge(x)
    y = x > 0 ? (x, x) : x
    return y
end
