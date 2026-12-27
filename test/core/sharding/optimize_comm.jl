using Reactant, Test, FileCheck

const addressable_devices = Reactant.addressable_devices()

const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"
const RunningOnGPU =
    lowercase(Reactant.XLA.platform_name(Reactant.XLA.default_backend())) in
    ("cuda", "rocm")

function rotate(x)
    y = x[1:100, :]
    x[1:924, :] = x[101:1024, :]
    x[925:1024, :] = y
    return nothing
end
function pad(x)
    return Reactant.@opcall pad(x, eltype(x)(0); low=[5, 0], high=[15, 0], interior=[0, 0])
end

function dus(x, y)
    x[6:(size(x, 1) - 15), :] = y
    return nothing
end

function dus2(x, y)
    x[6:(size(x, 1) - 15), 2:11] = y
    return nothing
end

function interior_stencil(x)
    M = size(x, 1) - 2
    inside = (2 .<= (1:M) .<= (M - 1))
    g = x[2:(M + 1), :] .^ 2
    f = 2 .* g .+ x[3:(M + 2), :]
    return ifelse.(inside, f, g)
end

function multirot(x)
    xs = [
        Reactant.Ops.rotate(x, size(x, 1) - 2, ; dimension=1),
        Reactant.Ops.rotate(x, size(x, 1) - 1, ; dimension=1),
        x,
        Reactant.Ops.rotate(x, 1, ; dimension=1),
        Reactant.Ops.rotate(x, 2, ; dimension=1),
    ]
    return sum(xs)
end

if length(addressable_devices) ≥ 8
    @testset "Rotate" begin
        N = min((length(Reactant.devices()) ÷ 2) * 2, 8)

        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 2, :), (:x, :y))
        sharding = Sharding.NamedSharding(mesh, (:x, :y))

        x = reshape(collect(Int, 1:(1024 * 12)), 1024, 12)
        rx = Reactant.to_rarray(x; sharding)

        hlo = @code_xla shardy_passes = :to_mhlo_shardings rotate(rx)
        @test @filecheck begin
            @check_not "all-to-all"
            @check_not "all-reduce"
            @check_not "all-gather"
            @check "collective-permute"
            hlo
        end

        rotate(x)
        @jit shardy_passes = :to_mhlo_shardings rotate(rx)
        @test all(x .== convert(Array, rx))
    end

    @testset "Pad" begin
        N = min((length(Reactant.devices()) ÷ 2) * 2, 8)

        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 2, :), (:x, :y))
        sharding = Sharding.NamedSharding(mesh, (:x, :y))

        x = reshape(collect(Int, 1:(1024 * 12)), 1024, 12)
        rx = Reactant.to_rarray(x; sharding)

        hlo = @code_xla shardy_passes = :to_mhlo_shardings pad(rx)
        @test @filecheck begin
            @check_not "all-to-all"
            @check_not "all-reduce"
            @check_not "all-gather"
            @check "collective-permute"
            hlo
        end

        # No non reactant version available res = pad(x)
        r_res = @jit shardy_passes = :to_mhlo_shardings pad(rx)
        # @test all(res .== convert(Array, r_res))
    end

    @testset "DUS" begin
        N = min((length(Reactant.devices()) ÷ 2) * 2, 8)

        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 2, :), (:x, :y))
        sharding = Sharding.NamedSharding(mesh, (:x, :y))

        M = 1024

        x = reshape(collect(Int, 1:(M * 12)), M, 12)
        y = reshape(collect(Int, 1000 * (1:((M - 20) * 12))), M - 20, 12)
        rx = Reactant.to_rarray(x; sharding)
        ry = Reactant.to_rarray(y; sharding)

        hlo = @code_xla shardy_passes = :to_mhlo_shardings dus(rx, ry)
        @test @filecheck begin
            @check_not "all-to-all"
            @check_not "all-reduce"
            @check_not "all-gather"
            @check "collective-permute"
            hlo
        end

        dus(x, y)
        @jit shardy_passes = :to_mhlo_shardings dus(rx, ry)
        @test all(x .== convert(Array, rx))
        @test all(y .== convert(Array, ry))
    end

    @testset "DUS2" begin
        N = min((length(Reactant.devices()) ÷ 2) * 2, 8)

        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 2, :), (:x, :y))
        sharding = Sharding.NamedSharding(mesh, (:x, :y))

        M = 1024

        x = reshape(collect(Int, 1:(M * 12)), M, 12)
        y = reshape(collect(Int, 1000 * (1:((M - 20) * 10))), M - 20, 10)
        rx = Reactant.to_rarray(x; sharding)
        ry = Reactant.to_rarray(y; sharding)

        hlo = @code_xla shardy_passes = :to_mhlo_shardings dus2(rx, ry)
        @test @filecheck begin
            @check_not "all-to-all"
            @check_not "all-reduce"
            @check_not "all-gather"
            @check "collective-permute"
            hlo
        end

        dus2(x, y)
        @jit shardy_passes = :to_mhlo_shardings dus2(rx, ry)
        @test all(x .== convert(Array, rx))
        @test all(y .== convert(Array, ry))
    end

    @testset "MultiRotate" begin
        N = min((length(Reactant.devices()) ÷ 2) * 2, 8)

        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 2, :), (:x, :y))
        sharding = Sharding.NamedSharding(mesh, (:x, :y))

        x = reshape(collect(Int, 1:(1024 * 12)), 1024, 12)
        rx = Reactant.to_rarray(x; sharding)

        hlo = @code_xla shardy_passes = :to_mhlo_shardings multirot(rx)
        @test @filecheck begin
            @check_not "all-to-all"
            @check_not "all-reduce"
            @check_not "all-gather"
            @check_count 2 "%collective-permute{{(-start)?[.0-9]*}} ="
            @check_not "%collective-permute{{(-start)?[.0-9]*}} ="

            hlo
        end
    end

    # A stencil on the interior of a sharded dimension. The constant mask lets the main
    # pipeline turn the select into a DUS of the stencil computed on the window only, and
    # the window [1, M-1) is not on the shard boundary: the DUS and the slice of `g` it
    # leaves behind would each exchange halos. The communication optimizer moves the
    # slices down to the DUS (dus_sink_slices_comm): the stencil is computed at the full
    # extent (258 rows, no 256-row intermediate is left) and the DUS gets the slice at its
    # window, which XLA partitions without communication.
    @testset "Interior stencil" begin
        N = min((length(Reactant.devices()) ÷ 2) * 2, 8)

        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 2, :), (:x, :y))
        sharding = Sharding.NamedSharding(mesh, (:x, :y))

        x = reshape(collect(Float64, 1:(258 * 12)), 258, 12)
        rx = Reactant.to_rarray(x; sharding)

        # The update of the DUS (the stencil on the 254 interior rows) is recomputed at
        # the 256-row extent of the DUS operand and the DUS is given a slice of it at its
        # own window; nothing is left computed at the narrowed 254-row extent.
        hlo = @code_hlo shardy_passes = :to_mhlo_shardings interior_stencil(rx)
        @test @filecheck begin
            @check_not "stablehlo.multiply{{.*}}tensor<{{(254x12|12x254)}}xf64>"
            @check "stablehlo.multiply{{.*}}tensor<{{(256x12|12x256)}}xf64>"
            @check "stablehlo.dynamic_update_slice"
            hlo
        end

        res = @jit shardy_passes = :to_mhlo_shardings interior_stencil(rx)
        @test convert(Array, res) == interior_stencil(x)
    end
end

function wrap(x, result=nothing)
    res = similar(x, size(x, 1) + 2 + 3)
    res[1:3] = x[(end - 2):end]
    res[4:(3 + size(x, 1))] = x
    res[(3 + size(x, 1) + 1):end] = x[1:2]
    if result !== nothing
        copyto!(@view(result[1:(size(x, 1) + 2 + 3)]), res)
    else
        result = res
    end
    return result
end

@testset "Wrap Size" begin
    if length(addressable_devices) ≥ 2
        @testset "Wrap Size ($Size)" for Size in [20, 22, 28]
            N = 2
            mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 2), (:x,))
            sharding = Sharding.NamedSharding(mesh, (:x,))

            x = reshape(collect(Int32, 1:Size), Size)
            rx = Reactant.to_rarray(x; sharding)
            Size2 = Size + 3 + 3
            ry = Reactant.to_rarray(reshape(collect(Int32, 1:Size2), Size2); sharding)

            hlo = @code_xla shardy_passes = :to_mhlo_shardings wrap(rx, ry)

            if RunningOnGPU
                @test @filecheck begin
                    @check_not "all-to-all"
                    @check_not "all-reduce"
                    @check_count 1 "%collective-permute{{(-start)?[.0-9]*}} ="
                    @check_not "%collective-permute{{(-start)?[.0-9]*}} ="
                    @check_not "%all-gather{{(-start)?[.0-9]*}} ="

                    hlo
                end
            else
                @test @filecheck begin
                    @check_not "all-to-all"
                    @check_not "all-reduce"
                    @check_count 2 "%collective-permute{{(-start)?[.0-9]*}} ="
                    @check_not "%collective-permute{{(-start)?[.0-9]*}} ="
                    @check_not "%all-gather{{(-start)?[.0-9]*}} ="

                    hlo
                end
            end

            y = wrap(x)

            rx2 = @jit shardy_passes = :to_mhlo_shardings wrap(rx, ry)
            @test all(y .== convert(Array, ry)[1:(Size + 2 + 3)])

            x = reshape(collect(Int32, 1:Size), Size)
            rx = Reactant.to_rarray(x; sharding)
        end
    end
end

function nrotate(x, amt)
    res = similar(x)
    res[(end - amt + 1):end] = x[1:amt]
    res[1:(end - amt)] = x[(amt + 1):end]
    return res
end

function multirotate_left(x, sz)
    if size(x, 1) != sz
        x = x[1:sz]
    end
    return (nrotate(x, 2), nrotate(x, 1), x)
end

function multirotate_right(x, sz)
    if size(x, 1) != sz
        x = x[1:sz]
    end
    return (x, nrotate(x, size(x, 1) - 1), nrotate(x, size(x, 1) - 2))
end

function multirotate_both(x, sz)
    if size(x, 1) != sz
        x = x[1:sz]
    end
    return (nrotate(x, 1), x, nrotate(x, size(x, 1) - 1), nrotate(x, size(x, 1) - 2))
end

@testset "MultiRotate" begin
    if length(addressable_devices) ≥ 2 && !RunningOnTPU
        @testset "MultiRotate $mr $sz" for mr in (
                multirotate_left, multirotate_right, multirotate_both
            ),
            sz in (20, 21)

            N = min((length(Reactant.devices()) ÷ 2) * 2, 2)

            mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 2), (:x,))
            sharding = Sharding.NamedSharding(mesh, (:x,))

            size2 = N * div(sz + N - 1, N)
            x = collect(Int, 1:size2)
            rx = Reactant.to_rarray(x; sharding)

            hlo = repr(@code_xla shardy_passes = :to_mhlo_shardings mr(rx, sz))
            y = mr(x, sz)

            Nallgathers = length(collect(eachmatch(r"%all-gather(-start)?[\.0-9]* =", hlo)))
            Ncollectives = length(
                collect(eachmatch(r"%collective-permute(-start)?[\.0-9]* =", hlo))
            )

            is_ifrt = Reactant.XLA.runtime() isa Val{:IFRT}
            expected_allgathers = (size2 == sz || is_ifrt) ? 0 : length(y)
            expected_collectives = mr == multirotate_both ? 2 : 1

            # GPU will fuse together into a single async collective
            if RunningOnGPU
                expected_collectives = 1
                if expected_allgathers != 0
                    expected_allgathers = 1
                end
            end

            if Nallgathers != expected_allgathers || Ncollectives != expected_collectives
                # for debugging print hlo
                println(hlo)
            end

            @test Nallgathers == expected_allgathers
            @test Ncollectives == expected_collectives

            @test @filecheck begin
                @check_not "all-to-all"
                @check_not "all-reduce"
                hlo
            end

            if is_ifrt && mr == multirotate_right && size2 != sz
                # On IFRT, output 0 (`x[1:sz]`) stays sharded with per-shard shape matching
                # `%param`, so after SPMD it is a direct passthrough of `%param`; because
                # the global input (`size2`) and output (`sz`) shapes differ, Reactant
                # cannot set `tf.aliasing_output`, so XLA inserts a single `copy(%param)`.
                @test @filecheck begin
                    @check_not "copy("
                    @check_not "copy-"
                    @check "%copy{{[.0-9]*}} = {{.*}} copy(%param)"
                    @check_not "copy("
                    @check_not "copy-"
                    hlo
                end
            else
                @test @filecheck begin
                    @check_not "copy"
                    hlo
                end
            end

            ry = @jit shardy_passes = :to_mhlo_shardings mr(rx, sz)

            for (z, rz) in zip(y, ry)
                @test all(z .== convert(Array, rz))
            end
        end
    else
        if RunningOnTPU
            @warn "Skipping MultiRotate test on TPU"
        end
    end
end

function multislice_both(x, sz)
    if size(x, 1) != sz
        x = x[1:sz]
    end
    return (x[5:14], x[6:15], x[7:16], x[8:17])
end

@testset "MultiSlice" begin
    if length(addressable_devices) ≥ 2 && !RunningOnTPU
        @testset "MultiSlice $size" for size in (20, 21)
            N = min((length(Reactant.devices()) ÷ 2) * 2, 2)

            mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 2), (:x,))
            sharding = Sharding.NamedSharding(mesh, (:x,))

            size2 = N * div(size + N - 1, N)
            x = collect(Int, 0:(size2 - 1))
            rx = Reactant.to_rarray(x; sharding)

            hlo = repr(@code_xla shardy_passes = :to_mhlo_shardings multislice_both(rx, size))
            y = multislice_both(x, size)

            @test @filecheck begin
                @check_not "all-to-all"
                @check_not "all-reduce"
                @check_not "copy"
                hlo
            end

            @test length(
                collect(eachmatch(r"%collective-permute(-start)?[\.0-9]* =", hlo))
            ) == 2
            @test length(collect(eachmatch(r"%all-gather(-start)?[\.0-9]* =", hlo))) == 0

            ry = @jit shardy_passes = :to_mhlo_shardings multislice_both(rx, size)

            for (z, rz) in zip(y, ry)
                @test all(z .== convert(Array, rz))
            end
        end
    else
        if RunningOnTPU
            @warn "Skipping MultiSlice test on TPU"
        end
    end
end
