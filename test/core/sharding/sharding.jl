using Reactant, Test, Enzyme, FileCheck

const addressable_devices = Reactant.addressable_devices()
const RunningOnTPU = Reactant.XLA.platform_name(Reactant.XLA.default_backend()) == "tpu"

function fn_test1(x)
    y = x .+ x
    x .+= 1
    z = x .* y
    return y, x, z
end

@testset "Number" begin
    if length(addressable_devices) ≥ 2
        mesh = Sharding.Mesh(collect(Int64, 0:(length(addressable_devices) - 1)), ("x",))
        ConcreteRNumber(2.0; sharding=Sharding.Replicated(mesh))
    end
end

@testset "Device Addressability" begin
    for d in Reactant.devices()
        @test Reactant.XLA.is_addressable(d) isa Bool
    end
end

@testset "copyto! with sharded arrays (#3844)" begin
    if length(addressable_devices) ≥ 2
        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:2], 2, 1), (:x, :y))
        sharding = Sharding.DimsSharding(mesh, (1, 2), (:x, :y))
        data = reshape(collect(1.0:32.0), 8, 4, 1)

        @testset "host -> device" begin
            c = Reactant.to_rarray(zeros(8, 4, 1); sharding)
            @test copyto!(c, data) === c
            @test Array(c) == data
            @test @jit(sum(c)) ≈ sum(data)

            c = Reactant.to_rarray(zeros(8, 4, 1); sharding)
            c .= data
            @test Array(c) == data

            c = Reactant.to_rarray(zeros(8, 4, 1); sharding)
            view(c, 2:7, 2:3, 1:1) .= data[2:7, 2:3, 1:1]
            expected = zeros(8, 4, 1)
            expected[2:7, 2:3, 1:1] .= data[2:7, 2:3, 1:1]
            @test Array(c) == expected
        end

        @testset "device -> host" begin
            c = Reactant.to_rarray(data; sharding)
            @test Array(c) == data
        end

        # `copyto!` with offsets is only supported for `ConcretePJRTArray`s, and
        # `copyto!(::Array, ::ConcreteIFRTArray)` only supports single-shard arrays
        if Reactant.to_rarray(data; sharding) isa ConcretePJRTArray
            mesh2 = Sharding.Mesh([0 1;], ("x", "y"))
            host = collect(101.0:140.0)

            @testset "offsets: $name" for (name, sh) in (
                ("dim 1", sharding),
                ("dim 2", Sharding.NamedSharding(mesh2, (nothing, "y", nothing))),
                ("replicated", Sharding.NamedSharding(mesh2, (nothing, nothing, nothing))),
            )
                # (dest offset, src offset, length): the whole array, ranges spanning
                # all shards, and ranges only overlapping some of the shards
                @testset "doffs=$doffs soffs=$soffs n=$n" for (doffs, soffs, n) in (
                    (1, 1, 32),
                    (5, 3, 10),
                    (1, 1, 3),
                    (6, 2, 3),
                    (30, 7, 3),
                    (17, 9, 16),
                    (2, 1, 30),
                )
                    c = Reactant.to_rarray(data; sharding=sh)
                    expected = copy(data)
                    copyto!(expected, doffs, host, soffs, n)
                    @test copyto!(c, doffs, host, soffs, n) === c
                    @test Array(c) == expected

                    c = Reactant.to_rarray(data; sharding=sh)
                    expected = copy(host)
                    copyto!(expected, doffs, vec(data), soffs, n)
                    @test copyto!(copy(host), doffs, c, soffs, n) == expected
                    @test Array(c) == data
                end

                c = Reactant.to_rarray(data; sharding=sh)
                @test copyto!(zeros(8, 4, 1), c) == data
            end
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "similar of a sharded array with other dimensions" begin
    if length(addressable_devices) ≥ 2
        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:2], 2), (:x,))
        x = Reactant.to_rarray(ones(4); sharding=Sharding.NamedSharding(mesh, (:x,)))

        y = similar(x, Float64, (40,))
        @test y.sharding.device_to_array_slices == [(1:20,), (21:40,)]
        copyto!(y, collect(1.0:40.0))
        @test Array(y) == 1:40

        y_small = similar(y, Float32, (2,))
        @test eltype(y_small) == Float32
        @test y_small.sharding.device_to_array_slices == [(1:1,), (2:2,)]
        copyto!(y_small, Float32[1, 2])
        @test Array(y_small) == Float32[1, 2]

        y_same = similar(x, Float32)
        @test eltype(y_same) == Float32
        @test y_same.sharding.device_to_array_slices == x.sharding.device_to_array_slices
        copyto!(y_same, Float32[1, 2, 3, 4])
        @test Array(y_same) == Float32[1, 2, 3, 4]

        y_one = similar(x, Float64, (1,))
        @test y_one.sharding.device_to_array_slices == [(1:1,), (1:1,)]
        @test y_one.sharding.sharding.partition_spec == [[nothing]]
        copyto!(y_one, [7.0])
        @test Array(y_one) == [7.0]

        y_nd = similar(x, Float64, (5,))
        if y_nd isa ConcretePJRTArray
            @test y_nd.sharding.device_to_array_slices == [(1:5,), (1:5,)]
            @test y_nd.sharding.sharding.partition_spec == [[nothing]]
        end
        copyto!(y_nd, collect(1.0:5.0))
        @test Array(y_nd) == 1:5

        y_2d = similar(x, Float64, (4, 3))
        @test size(y_2d) == (4, 3)
        @test y_2d.sharding.device_to_array_slices == [(1:4, 1:3), (1:4, 1:3)]
        data_2d = reshape(collect(1.0:12.0), 4, 3)
        copyto!(y_2d, data_2d)
        @test Array(y_2d) == data_2d

        y_1d = similar(view(y_2d, :, 1))
        @test size(y_1d) == (4,)
        @test y_1d.sharding.device_to_array_slices == [(1:4,), (1:4,)]
        copyto!(y_1d, collect(1.0:4.0))
        @test Array(y_1d) == 1:4

        dev = Reactant.devices()[2]
        u = Reactant.to_rarray(ones(4); device=dev)
        v = similar(u, Float64, (40,))
        @test v.sharding isa Sharding.NoShardInfo
        if v isa ConcretePJRTArray
            @test Reactant.XLA.device(v) == dev
        end
        copyto!(v, collect(1.0:40.0))
        @test Array(v) == 1:40
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Sharding Across 2 Devices" begin
    if length(addressable_devices) ≥ 2
        mesh = Sharding.Mesh([0 1;], ("x", "y"))

        data_sharding = Sharding.NamedSharding(mesh, ("y", nothing, "x"))
        data_sharding2 = Sharding.NamedSharding(mesh, (nothing, "x", nothing))
        data_sharding3 = Sharding.NamedSharding(mesh, (nothing, nothing, nothing)) # fully replicated data

        data = reshape(collect(1:(16 * 4 * 12)) ./ (16 * 4 * 12), 16, 4, 12)

        cdata = Reactant.to_rarray(data)
        cdata_sharded = Reactant.to_rarray(data; sharding=data_sharding)
        cdata_sharded2 = Reactant.to_rarray(data; sharding=data_sharding2)
        cdata_sharded3 = Reactant.to_rarray(data; sharding=data_sharding3)

        @test data ≈ Array(cdata)
        @test data ≈ Array(cdata_sharded)
        @test data ≈ Array(cdata_sharded2)
        @test data ≈ Array(cdata_sharded3)

        @test cdata_sharded.sharding isa Sharding.ShardInfo{<:Sharding.NamedSharding}
        @test cdata_sharded2.sharding isa Sharding.ShardInfo{<:Sharding.NamedSharding}
        @test cdata_sharded3.sharding isa Sharding.ShardInfo{<:Sharding.NamedSharding}
        @test cdata.sharding isa Sharding.NoShardInfo

        true_res_y, true_res_x, true_res_z = fn_test1(data)

        for cd in (cdata, cdata_sharded, cdata_sharded2, cdata_sharded3)
            local res_y, res_x, res_z = @jit fn_test1(cd)
            @test Array(cd) ≈ Array(res_x)
            @test Array(res_y) ≈ true_res_y
            @test Array(res_z) ≈ true_res_z
            @test Array(res_x) ≈ true_res_x
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

predict(samples, w1, w2) = sin.(w2 * (w1 * tanh.(samples)))

fn_test2(x) = x .+ x'

fn_test3(x) = sum(x; dims=1)

@testset "Sharding Across 8 Devices" begin
    if length(addressable_devices) ≥ 8
        mesh = Sharding.Mesh(reshape(collect(Int64, 0:7), (4, 2)), ("data", "model"))

        x = reshape(collect(Float32, 1:16), 4, 4)
        x_ra = Reactant.to_rarray(
            x; sharding=Sharding.NamedSharding(mesh, ("data", "model"))
        )

        @test Array(@jit fn_test2(x_ra)) ≈ fn_test2(x)

        y_ra = @jit fn_test2(x_ra)
        @test Array(@jit fn_test2(y_ra)) ≈ fn_test2(fn_test2(x))

        @test Array(@jit fn_test3(x_ra)) ≈ fn_test3(x)

        samples = reshape(collect(Float32, 1:48), 4, 12)
        w1 = reshape(collect(Float32, 1:16), 4, 4)
        w2 = reshape(collect(Float32, 1:32), 8, 4)

        for (samples_sharding, w1_sharding, w2_sharding) in zip(
            (
                Sharding.NamedSharding(mesh, ("model", "data")),
                Sharding.NamedSharding(mesh, ("model", nothing)),
                Sharding.NamedSharding(mesh, (nothing, "data")),
                Sharding.DimsSharding(mesh, (2,), (:data,)),
            ),
            (
                Sharding.NamedSharding(mesh, ("model", "data")),
                Sharding.NamedSharding(mesh, (nothing, "data")),
                Sharding.NoSharding(),
                Sharding.DimsSharding(mesh, (-2,), (:model,)),
            ),
            (
                Sharding.NamedSharding(mesh, ("model", "data")),
                Sharding.NoSharding(),
                Sharding.NoSharding(),
                Sharding.NamedSharding(mesh, ("model", "data")),
            ),
        )
            samples_ra = Reactant.to_rarray(samples; sharding=samples_sharding)
            w1_ra = Reactant.to_rarray(w1; sharding=w1_sharding)
            w2_ra = Reactant.to_rarray(w2; sharding=w2_sharding)

            @test Array(@jit(predict(samples_ra, w1_ra, w2_ra))) ≈ predict(samples, w1, w2)
        end

        @testset "No Crash" begin
            y_ra = Reactant.to_rarray(2.0; track_numbers=Number)
            @test Array(@jit(./(x, y_ra))) ≈ x ./ 2.0
        end
    end
end

@testset "Sharding with non-iota mesh" begin
    if length(addressable_devices) ≥ 8 && Reactant.XLA.runtime() isa Val{:IFRT}
        mesh = Sharding.Mesh(reshape([4, 6, 0, 2, 7, 3, 1, 5], 4, 2), ("data", "model"))
        x = reshape(collect(Float32, 1:16), 4, 4)
        x_ra = Reactant.to_rarray(
            x; sharding=Sharding.NamedSharding(mesh, ("data", "model"))
        )
        @test Array(x_ra) ≈ x
        @test Array(@jit fn_test2(x_ra)) ≈ fn_test2(x)
        @test Reactant.to_number(@jit sum(x_ra)) ≈ sum(x)

        @test Array(@jit shardy_passes = :to_mhlo_shardings fn_test3(x_ra)) ≈ fn_test3(x)
        @test Reactant.to_number(@jit shardy_passes = :to_mhlo_shardings sum(x_ra)) ≈ sum(x)

        x_nd = reshape(collect(Float32, 1:20), 4, 5)
        x_nd_ra = Reactant.to_rarray(
            x_nd; sharding=Sharding.NamedSharding(mesh, ("data", "model"))
        )
        @test Array(x_nd_ra) ≈ x_nd
        @test Array(@jit shardy_passes = :to_mhlo_shardings x_nd_ra .+ x_nd_ra) ≈
            x_nd .+ x_nd
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Multiple Axis Partition Spec" begin
    if length(addressable_devices) ≥ 8
        mesh = Sharding.Mesh(reshape(collect(Int64, 0:7), 2, 4), ("data", "model"))
        x = reshape(collect(Float32, 1:64), 8, 8)
        x_ra = Reactant.to_rarray(
            x; sharding=Sharding.NamedSharding(mesh, (("data", "model"), nothing))
        )
        @test Array(@jit shardy_passes = :none fn_test2(x_ra)) ≈ fn_test2(x)
        @test Reactant.to_number(@jit shardy_passes = :none sum(x_ra)) ≈ sum(x)

        @test Array(@jit shardy_passes = :to_mhlo_shardings fn_test3(x_ra)) ≈ fn_test3(x)
        @test Reactant.to_number(@jit shardy_passes = :to_mhlo_shardings sum(x_ra)) ≈ sum(x)
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Open Axis Partition Spec" begin
    if length(addressable_devices) ≥ 8
        mesh = Sharding.Mesh(reshape(collect(Int64, 0:7), 2, 4), ("data", "model"))
        x = reshape(collect(Float32, 1:16), 4, 4)
        x_ra = Reactant.to_rarray(
            x;
            sharding=Sharding.NamedSharding(
                mesh, ("model", nothing); is_closed=(false, false)
            ),
        )

        @test Array(@jit shardy_passes = :none fn_test2(x_ra)) ≈ fn_test2(x)
        @test Reactant.to_number(@jit shardy_passes = :none sum(x_ra)) ≈ sum(x)

        @test Array(@jit shardy_passes = :to_mhlo_shardings fn_test3(x_ra)) ≈ fn_test3(x)
        @test Reactant.to_number(@jit shardy_passes = :to_mhlo_shardings sum(x_ra)) ≈ sum(x)
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

fn_test4(x, y) = x .+ sin.(y')

@testset "Multiple Mesh Sharding" begin
    if length(addressable_devices) ≥ 8 && Reactant.XLA.runtime() isa Val{:IFRT}
        mesh1 = Sharding.Mesh(reshape(collect(Int64, 0:7), (4, 2)), ("m1_x", "m1_y"))
        mesh2 = Sharding.Mesh(
            reshape([4, 6, 0, 2, 7, 3, 1, 5], 2, 2, 2), ("m2_x", "m2_y", "m2_z")
        )

        x = reshape(collect(Float32, 1:32), 8, 4)
        y = reshape(collect(Float32, 1:32), 4, 8)

        x_ra = Reactant.to_rarray(
            x; sharding=Sharding.NamedSharding(mesh1, ("m1_y", "m1_x"))
        )
        y_ra = Reactant.to_rarray(
            y; sharding=Sharding.NamedSharding(mesh2, ("m2_y", nothing))
        )

        res = @jit fn_test4(x_ra, y_ra)
        @test Array(res) ≈ fn_test4(x, y)
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

fn_sum_two(x, y) = sum(x) + sum(y)

@testset "Meshes on Different Devices (#3943)" begin
    if length(addressable_devices) ≥ 4
        devices = Reactant.devices()
        mesh12 = Sharding.Mesh(reshape(devices[1:2], 2), (:d,))
        mesh34 = Sharding.Mesh(reshape(devices[3:4], 2), (:d,))

        x = Reactant.TestUtils.construct_test_array(Float64, 8, 2)
        x_ra12 = Reactant.to_rarray(x; sharding=Sharding.DimsSharding(mesh12, (2,), (:d,)))
        x_ra34 = Reactant.to_rarray(x; sharding=Sharding.DimsSharding(mesh34, (2,), (:d,)))

        # The meshes have the same axes and logical device ids, but are placed on a
        # different set of devices
        @test_throws "All meshes must have the same device ids" @compile fn_sum_two(
            x_ra12, x_ra34
        )

        # Different meshes placed on the same set of devices are fine
        mesh12_2 = Sharding.Mesh(reshape(devices[1:2], 2), (:d,))
        y_ra12 = Reactant.to_rarray(
            x; sharding=Sharding.DimsSharding(mesh12_2, (2,), (:d,))
        )
        @test @jit(fn_sum_two(x_ra12, y_ra12)) ≈ 2 * sum(x)
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Reshards Left by Propagation" begin
    if length(addressable_devices) ≥ 4
        mesh = Sharding.Mesh(reshape(collect(Int64, 0:3), 2, 2), ("x", "y"))
        x = reshape(collect(Float32, 1:64), 8, 8)

        # A concatenation takes the sharding of one operand, and propagation reshards
        # the other one to it
        @testset "$sharding1 and $sharding2" for (sharding1, sharding2) in (
            (("x", "y"), ("y", "x")), (("x", nothing), (nothing, "y"))
        )
            x_ra1 = Reactant.to_rarray(x; sharding=Sharding.NamedSharding(mesh, sharding1))
            x_ra2 = Reactant.to_rarray(x; sharding=Sharding.NamedSharding(mesh, sharding2))

            # Exported modules must stay pure StableHLO (no `mhlo.copy`) for PJRT plugins
            # such as TPU that serialize via `HloLegalizeToStablehloPass`.
            hlo_default = repr(
                @code_hlo shardy_passes = :post_sdy_propagation vcat(x_ra1, x_ra2)
            )
            hlo_mhlo = repr(@code_hlo shardy_passes = :to_mhlo_shardings vcat(x_ra1, x_ra2))
            @test !occursin("mhlo.copy", hlo_default)
            @test !occursin("mhlo.copy", hlo_mhlo)
            @test occursin("custom_call @Sharding", hlo_default)
            @test occursin("custom_call @Sharding", hlo_mhlo)

            @test Array(@jit vcat(x_ra1, x_ra2)) ≈ vcat(x, x)
            @test Array(@jit shardy_passes = :to_mhlo_shardings vcat(x_ra1, x_ra2)) ≈
                vcat(x, x)
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Sharding Constraint" begin
    if length(addressable_devices) ≥ 8
        mesh = Sharding.Mesh(reshape(collect(Int64, 0:7), 2, 4), ("data", "model"))

        x = reshape(collect(Float32, 1:16), 4, 4)
        x_ra = Reactant.to_rarray(
            x; sharding=Sharding.NamedSharding(mesh, ("data", "model"))
        )

        constraint = Sharding.NamedSharding(mesh, ("model", nothing))

        function fn_with_constraint(x)
            y = x .+ x
            return Reactant.@opcall sharding_constraint(y, constraint)
        end

        hlo = @code_hlo shardy_passes = :none fn_with_constraint(x_ra)
        @test @filecheck begin
            @check "sharding_constraint"
            repr(hlo)
        end
        hlo = @code_hlo shardy_passes = :to_mhlo_shardings fn_with_constraint(x_ra)
        @test @filecheck begin
            @check_not "sharding_constraint"
            repr(hlo)
        end
        @test length(collect(eachmatch(r"mhlo.sharding", repr(hlo)))) == 5

        z = Reactant.to_rarray(x; sharding=constraint)
        res = @jit fn_with_constraint(x_ra)

        @test x .+ x ≈ Array(res)

        z_hlo_sharding = Reactant.Sharding.HloSharding(z.sharding, size(z)).hlo_sharding
        res_hlo_sharding =
            Reactant.Sharding.HloSharding(res.sharding, size(res)).hlo_sharding
        x_ra_hlo_sharding =
            Reactant.Sharding.HloSharding(x_ra.sharding, size(x_ra)).hlo_sharding

        @test string(z_hlo_sharding) == string(res_hlo_sharding)
        @test string(res_hlo_sharding) != string(x_ra_hlo_sharding)

        # Test we can compile even when there is an intermediate sharding
        x_ra_no_sharding = Reactant.to_rarray(x)

        hlo = @code_hlo shardy_passes = :none fn_with_constraint(x_ra_no_sharding)
        @test @filecheck begin
            @check "sharding_constraint"
            repr(hlo)
        end
        hlo = @code_hlo shardy_passes = :to_mhlo_shardings fn_with_constraint(
            x_ra_no_sharding
        )
        @test @filecheck begin
            @check_not "sharding_constraint"
            repr(hlo)
        end
        @test length(collect(eachmatch(r"mhlo.sharding", repr(hlo)))) == 5

        res = @jit fn_with_constraint(x_ra_no_sharding)
        @test x .+ x ≈ Array(res)

        z_hlo_sharding = Reactant.Sharding.HloSharding(z.sharding, size(z)).hlo_sharding
        res_hlo_sharding =
            Reactant.Sharding.HloSharding(res.sharding, size(res)).hlo_sharding
        x_ra_hlo_sharding =
            Reactant.Sharding.HloSharding(x_ra.sharding, size(x_ra)).hlo_sharding

        @test string(z_hlo_sharding) == string(res_hlo_sharding)
        @test string(res_hlo_sharding) != string(x_ra_hlo_sharding)
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Sharding with non-divisible axes sizes" begin
    if length(Reactant.addressable_devices()) ≥ 8
        mesh = Sharding.Mesh(reshape(collect(Int64, 0:7), 2, 4), ("data", "model"))
        x = reshape(collect(Float32, 1:14), 2, 7)
        x_ra = Reactant.to_rarray(
            x; sharding=Sharding.NamedSharding(mesh, ("data", "model"))
        )

        @test Array(@jit shardy_passes = :none sum(x_ra; dims=2)) ≈ sum(x; dims=2)
        @test Array(@jit shardy_passes = :to_mhlo_shardings sum(x_ra; dims=2)) ≈
            sum(x; dims=2)
        @test Array(@jit optimize_then_pad = false sum(x_ra; dims=2)) ≈ sum(x; dims=2)

        x = reshape(collect(Float32, 1:25), 5, 5)
        x_ra = Reactant.to_rarray(
            x; sharding=Sharding.NamedSharding(mesh, ("data", "model"))
        )

        @test Array(@jit shardy_passes = :none fn_test2(x_ra)) ≈ fn_test2(x)
        @test Array(@jit shardy_passes = :to_mhlo_shardings fn_test2(x_ra)) ≈ fn_test2(x)
        @test Array(@jit optimize_then_pad = false fn_test2(x_ra)) ≈ fn_test2(x)

        if Reactant.XLA.runtime() isa Val{:IFRT}
            x_nd = reshape(collect(Float32, 1:14), 2, 7)
            x_nd_ra = Reactant.to_rarray(
                x_nd; sharding=Sharding.NamedSharding(mesh, ("data", "model"))
            )
            add_self(a) = a .+ a

            hlo_keep = repr(
                @code_hlo shardy_passes = :post_sdy_propagation add_self(x_nd_ra)
            )
            @test @filecheck begin
                @check_label "@main"
                @check_same "-> (tensor<7x2xf32>"
                @check_same "sdy.sharding = #sdy.sharding<@"
                @check_same "[{\"model\"}, {\"data\"}]"
                hlo_keep
            end

            hlo_trunc = repr(
                @code_hlo shardy_passes = :post_sdy_propagation update_non_divisible_input_output_shardings =
                    true add_self(x_nd_ra)
            )
            @test @filecheck begin
                @check_label "@main"
                @check_same "-> (tensor<7x2xf32>"
                @check_same "sdy.sharding = #sdy.sharding<@"
                @check_same "[{}, {\"data\"}]"
                hlo_trunc
            end

            @test Array(@jit shardy_passes = :to_mhlo_shardings add_self(x_nd_ra)) ≈
                add_self(x_nd)
        end

        if length(Reactant.addressable_devices()) ≥ 12
            @testset "Handle Sub-Axis Info" begin
                @test Reactant.to_rarray(
                    Reactant.TestUtils.construct_test_array(Float32, 142, 142);
                    sharding=Sharding.NamedSharding(
                        Sharding.Mesh(reshape(0:11, 3, 4), (:x, :y)), (:x, :y)
                    ),
                ) isa Reactant.ConcreteRArray
            end
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "update_non_divisible_input_output_shardings" begin
    @test Reactant.CompileOptions().update_non_divisible_input_output_shardings === nothing
    @test Reactant.CompileOptions(;
        update_non_divisible_input_output_shardings=false
    ).update_non_divisible_input_output_shardings === false
    @test Reactant.CompileOptions(;
        update_non_divisible_input_output_shardings=true
    ).update_non_divisible_input_output_shardings === true
    @test Reactant.CompileOptions(;
        shardy_passes=Reactant.ShardyPropagationOptions()
    ).update_non_divisible_input_output_shardings === nothing
    @test Reactant.CompileOptions(;
        shardy_passes=Reactant.ShardyPropagationOptions(),
        update_non_divisible_input_output_shardings=true,
    ).update_non_divisible_input_output_shardings === true
    @test_throws ArgumentError Reactant.CompileOptions(;
        shardy_passes=Reactant.ShardyPropagationOptions(),
        update_non_divisible_input_output_shardings=false,
    )

    mlir_src = """
    module {
      sdy.mesh @mesh = <["x"=16, "y"=8]>
      func.func @main(
          %arg0: tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>})
          -> (tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {"x"}, {"y"}]>}) {
        %0 = stablehlo.add %arg0, %arg0 : tensor<64x1928x3848xf32>
        return %0 : tensor<64x1928x3848xf32>
      }
    }
    """

    keep_ir = repr(
        Reactant.Compiler.run_pass_pipeline_on_source(
            mlir_src,
            "sdy-propagation-pipeline{update-non-divisible-input-output-shardings=false}",
        ),
    )
    @test @filecheck begin
        @check_label "@main"
        @check_same "[{}, {\"x\"}, {\"y\"}]"
        @check_same "-> (tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {\"x\"}, {\"y\"}]>})"
        keep_ir
    end

    default_ir = repr(
        Reactant.Compiler.run_pass_pipeline_on_source(mlir_src, "sdy-propagation-pipeline")
    )
    @test @filecheck begin
        @check_label "@main"
        @check_same "[{}, {\"x\":(1)8}, {\"y\"}]"
        @check_same "-> (tensor<64x1928x3848xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}, {\"x\":(1)8}, {\"y\"}]>})"
        default_ir
    end

    # Verify non-divisible slice calculation matches XLA's ceil TileShape (e.g. 5 / 4 -> 2)
    mesh = Sharding.Mesh(reshape(collect(Int64, 0:7), 2, 4), ("data", "model"))
    hlo_sharding =
        convert(
            Sharding.HloSharding, Sharding.NamedSharding(mesh, ("data", "model"))
        ).hlo_sharding
    slices, needs_padding = Reactant.XLA.sharding_to_concrete_array_indices(
        hlo_sharding, (5, 5), mesh.logical_device_ids
    )
    @test needs_padding
    covered = falses(5, 5)
    for s in slices
        @test length(s[1]) ≤ 3 && length(s[2]) ≤ 2
        any(isempty, s) && continue
        covered[s...] .= true
    end
    @test all(covered)
end

# Tests from the examples in
# https://github.com/openxla/xla/blob/96d6678053d867099a42be9001c49b2ed7111afd/xla/hlo/ir/tile_assignment.h#L53-L68
@testset "Device List from Iota Tile" begin
    @test Reactant.XLA.generate_device_list_from_iota_tile(
        [4, 4, 1], #=tile_assignment_dimensions=#
        [4, 2, 2], #=iota_reshape_dims=#
        [1, 2, 3], #=iota_transpose_perm=#
    ) == collect(0:15)

    @test Reactant.XLA.generate_device_list_from_iota_tile(
        [4, 4, 1], #=tile_assignment_dimensions=#
        [4, 2, 2], #=iota_reshape_dims=#
        [2, 1, 3], #=iota_transpose_perm=#
    ) == [0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15]

    @test Reactant.XLA.generate_device_list_from_iota_tile(
        [2, 4], #=tile_assignment_dimensions=#
        [4, 2], #=iota_reshape_dims=#
        [2, 1], #=iota_transpose_perm=#
    ) == [0, 2, 4, 6, 1, 3, 5, 7]
end

@testset "Sharding with Mutation" begin
    if length(addressable_devices) ≥ 8
        mesh = Sharding.Mesh(
            reshape(Reactant.addressable_devices()[1:8], 2, 2, 2), (:x, :y, :z)
        )

        x_ra = Reactant.to_rarray(
            Reactant.TestUtils.construct_test_array(Float32, 4, 5);
            sharding=Sharding.NamedSharding(mesh, ((:x, :y), :z)),
        )

        y_ra_arr = Reactant.TestUtils.construct_test_array(Float32, 5, 4)
        y_ra = Reactant.to_rarray(y_ra_arr; sharding=Sharding.NoSharding())
        y_ra_2 = Reactant.to_rarray(y_ra_arr; sharding=Sharding.NoSharding())

        function fn(x, y)
            z = x * y
            y[1:2, 1:2] .= 1
            return z
        end

        x_ra_arr = Array(x_ra)
        z_ra_arr = fn(x_ra_arr, y_ra_arr)

        z_ra = @jit shardy_passes = :none fn(x_ra, y_ra)
        y_ra_final = Array(y_ra)

        @test z_ra_arr ≈ Array(z_ra)
        @test y_ra_final[1:2, 1:2] ≈ y_ra_arr[1:2, 1:2]
        @test all(y_ra_final[1:2, 1:2] .== 1)

        z_ra2 = @jit shardy_passes = :to_mhlo_shardings fn(x_ra, y_ra_2)
        y_ra_final2 = Array(y_ra_2)

        @test z_ra_arr ≈ Array(z_ra2)
        @test y_ra_final[1:2, 1:2] ≈ y_ra_arr[1:2, 1:2]
        @test all(y_ra_final[1:2, 1:2] .== 1)
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

batched_sum_abs2(x) = only(Reactant.Ops.batch(d -> (sum(abs2, d),), [x], [size(x, 1)]))
batched_double!(x) = only(Reactant.Ops.batch(d -> (d .= 2 .* d; (d,)), [x], [size(x, 1)]))

@testset "Ops.batch of a sharded input (#4058)" begin
    if length(addressable_devices) ≥ 2
        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:2], 2), (:x,))
        x = reshape(collect(1.0:8.0), 2, 4)
        expected = vec(sum(abs2, x; dims=2))
        for sharding in (
            Sharding.NamedSharding(mesh, (:x, nothing)),
            Sharding.NamedSharding(mesh, (nothing, nothing)),
        )
            x_ra = Reactant.to_rarray(x; sharding)
            @test Array(@jit(batched_sum_abs2(x_ra))) ≈ expected
            @test Array(@jit(batched_double!(x_ra))) ≈ 2 .* x
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

struct ShardedResultWrapper3844{A}
    x::A
end

wrapped_add_one(w) = ShardedResultWrapper3844(w.x .+ 1)

@testset "Struct results wrapping sharded arrays (#3844)" begin
    if length(addressable_devices) ≥ 2
        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:2], 2, 1), (:x, :y))
        sharding = Sharding.DimsSharding(mesh, (1, 2), (:x, :y))
        data = reshape(collect(1.0:32.0), 8, 4, 1)

        @testset "custom struct" begin
            w = ShardedResultWrapper3844(Reactant.to_rarray(data; sharding))
            res = @jit wrapped_add_one(w)
            @test res isa ShardedResultWrapper3844
            @test typeof(res.x) == typeof(w.x)
            @test Array(res.x) == data .+ 1
            @test Array(w.x) == data
        end

        @testset "broadcast between views" begin
            a = Reactant.to_rarray(zeros(8, 4, 1); sharding)
            b = Reactant.to_rarray(data; sharding)
            view(a, 2:7, 2:3, 1:1) .= view(b, 2:7, 2:3, 1:1)

            expected = zeros(8, 4, 1)
            expected[2:7, 2:3, 1:1] .= data[2:7, 2:3, 1:1]
            @test Array(a) == expected
            @test Array(b) == data
            @test typeof(a) == typeof(b)
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Sharded Base.Pairs results (#3151)" begin
    if length(addressable_devices) ≥ 2
        mesh = Sharding.Mesh(Reactant.devices()[1:2], (:x,))
        sharding = Sharding.DimsSharding(mesh, (1,), (:x,))
        data = Float32[1, 2, 3, 4]
        xs = Reactant.to_rarray(data; sharding)

        res_homog = @jit((a -> pairs((; a=a .+ 1)))(xs))
        @test res_homog isa Base.Pairs{Symbol}
        @test typeof(res_homog[:a]) == typeof(xs)
        @test valtype(res_homog) == typeof(xs)
        @test Array(res_homog[:a]) ≈ data .+ 1

        res_heterog = @jit((a -> pairs((; a=a .+ 1, b=3)))(xs))
        @test res_heterog isa Base.Pairs{Symbol,Any}
        @test typeof(res_heterog[:a]) == typeof(xs)
        @test Array(res_heterog[:a]) ≈ data .+ 1
        @test res_heterog[:b] == 3

        res_arr = @jit((a -> pairs(a .+ 1))(xs))
        @test res_arr isa Base.Pairs{Int,Float32}
        @test typeof(values(res_arr)) == typeof(xs)
        @test Array(values(res_arr)) ≈ data .+ 1

        res_wide = @jit((a -> Base.Pairs{Symbol,Any}((; a=a .+ 1), (:a,)))(xs))
        @test res_wide isa Base.Pairs{Symbol,Any}
        @test typeof(res_wide[:a]) == typeof(xs)
        @test Array(res_wide[:a]) ≈ data .+ 1

        xsm = Reactant.to_rarray(copy(data); sharding)
        @jit((p -> (p[:a] .+= 1; nothing))(pairs((; a=xsm))))
        @test Array(xsm) ≈ data .+ 1
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Bad Codegen for Resharded Inputs: #1027" begin
    if length(addressable_devices) ≥ 12 && Reactant.XLA.runtime() isa Val{:IFRT}
        x_ra = Reactant.to_rarray(
            Reactant.TestUtils.construct_test_array(Float32, 32, 32);
            sharding=Sharding.NamedSharding(
                Sharding.Mesh(reshape(0:11, 3, 4), (:x, :y)), (:x, :y)
            ),
        )

        z_ra = Reactant.to_rarray(ones(Float32, 32, 32))

        function test1!(x, z)
            y = x .+ x'
            x .+= y
            z .= x
            return z
        end

        @jit test1!(x_ra, z_ra)

        @test @filecheck begin
            @check "SingleDeviceSharding"
            string(Reactant.XLA.sharding(z_ra.data.buffer))
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

function add_and_double!(fields)
    u, v = fields
    u.data .+= v.data
    v.data .*= 2
    return nothing
end

double_and_pass(x, y) = (2 .* x, y)

function assign_and_increment!(a, b, c)
    a .= b
    c .+= 1
    return nothing
end

@testset "Unmodified Resharded Inputs (#2234)" begin
    if length(addressable_devices) ≥ 4
        mesh = Sharding.Mesh(reshape(Reactant.devices()[1:4], 2, 2), (:x, :y))
        sharding = Sharding.DimsSharding(mesh, (1, 2), (:x, :y))
        x = Reactant.TestUtils.construct_test_array(Float32, 8, 8)
        y = x .+ 1

        @testset "reachable through two arguments" begin
            metric = Reactant.to_rarray(y)
            u = (; data=Reactant.to_rarray(x; sharding), metric)
            v = (; data=Reactant.to_rarray(y; sharding), metric)
            @jit add_and_double!((u, v))
            @test Array(u.data) ≈ x .+ y
            @test Array(v.data) ≈ 2 .* y
            @test Array(metric) ≈ y
        end

        @testset "returned" begin
            y_ra = Reactant.to_rarray(y)
            doubled, passed = @jit double_and_pass(Reactant.to_rarray(x; sharding), y_ra)
            @test Array(doubled) ≈ 2 .* x
            @test Array(passed) ≈ y
            @test !Sharding.is_sharded(passed)
        end

        @testset "assigned to another argument" begin
            a_ra = Reactant.to_rarray(x)
            b_ra = Reactant.to_rarray(y)
            c_ra = Reactant.to_rarray(x; sharding)
            @jit assign_and_increment!(a_ra, b_ra, c_ra)
            @test Array(a_ra) ≈ y
            @test Array(b_ra) ≈ y
            @test Array(c_ra) ≈ x .+ 1

            # Assigning between a sharded and an unsharded argument needs a reshard of the
            # value, which is not implemented
            d_ra = Reactant.to_rarray(y; sharding)
            @test_throws "TODO(#2234)" @jit assign_and_increment!(d_ra, b_ra, c_ra)
            @test_throws "TODO(#2234)" @jit assign_and_increment!(a_ra, d_ra, c_ra)
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

function inplace_sub!(x, y)
    x .-= y
    return nothing
end

@testset "Multiple Mesh Sharding" begin
    if length(addressable_devices) ≥ 12 && Reactant.XLA.runtime() isa Val{:IFRT}
        mesh1 = Sharding.Mesh(reshape(0:11, 2, 3, 2), (:x, :y, :z))
        mesh2 = Sharding.Mesh(permutedims(reshape(0:11, 2, 2, 3), (3, 2, 1)), (:p, :q, :r))

        jl_arr = reshape(collect(1:24), 2, 3, 4)

        x_ra_mesh1 = Reactant.to_rarray(
            jl_arr; sharding=Sharding.NamedSharding(mesh1, (:x, :y, :z))
        )
        y_ra_mesh2 = Reactant.to_rarray(
            jl_arr; sharding=Sharding.NamedSharding(mesh2, (:p, :q, :r))
        )

        res1 = @jit .+(x_ra_mesh1, y_ra_mesh2)
        @test res1 isa Reactant.ConcreteRArray
        @test Array(res1) ≈ jl_arr .+ jl_arr

        @jit inplace_sub!(res1, x_ra_mesh1)
        @test res1 isa Reactant.ConcreteRArray
        @test Array(res1) ≈ jl_arr

        @jit inplace_sub!(res1, y_ra_mesh2)
        @test res1 isa Reactant.ConcreteRArray
        @test Array(res1) ≈ zero.(jl_arr)
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Initialize Sharded Data" begin
    if length(addressable_devices) ≥ 12
        mesh = Sharding.Mesh(reshape(0:11, 2, 3, 2), (:x, :y, :z))

        x_ra_device = fill(ConcreteRArray, 1.0f0, 8, 9)
        @test x_ra_device isa ConcreteRArray
        @test eltype(x_ra_device) == Float32
        @test size(x_ra_device) == (8, 9)
        @test x_ra_device.sharding.sharding isa Sharding.NoSharding
        @test all(Array(x_ra_device) .== 1.0f0)

        x_ra_sharded = fill(
            ConcreteRArray,
            5.0f0,
            8,
            9;
            sharding=Sharding.NamedSharding(mesh, ((:x, :z), :y)),
        )
        @test x_ra_sharded isa ConcreteRArray
        @test eltype(x_ra_sharded) == Float32
        @test size(x_ra_sharded) == (8, 9)
        @test x_ra_sharded.sharding.sharding isa Sharding.NamedSharding
        @test all(Array(x_ra_sharded) .== 5.0f0)
        @test x_ra_sharded.sharding.sharding.partition_spec == [[:x, :z], [:y]]
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "ShardyPropagationOptions" begin
    if length(addressable_devices) ≥ 8
        mesh = Sharding.Mesh(reshape(0:7, 2, 4), (:x, :y))

        x_ra = Reactant.to_rarray(
            Reactant.TestUtils.construct_test_array(Float32, 4, 4);
            sharding=Sharding.NamedSharding(mesh, (:x, :y)),
        )

        shardy_options = Reactant.ShardyPropagationOptions(;
            enable_insert_explicit_collectives=true, conservative_propagation=true
        )

        @test (@jit shardy_passes = shardy_options fn_test2(x_ra)) ≈ fn_test2(x_ra)
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Compile-Only with More Devices" begin
    mesh = Sharding.Mesh(zeros(Int64, 2, 4), (:x, :y))

    @test begin
        x_ra = Reactant.to_rarray(
            Reactant.TestUtils.construct_test_array(Float32, 32, 32);
            sharding=Sharding.NamedSharding(mesh, (:x, :y)),
        )
        hlo = @code_xla sum(x_ra)
        @filecheck begin
            @check "num_partitions=8"
            repr(hlo)
        end
    end skip = RunningOnTPU
end

struct MyModel{D}
    decoder::D
end

(m::MyModel)(x) = m.decoder * x

@testset "Sharding with Enzyme.gradient" begin
    if length(addressable_devices) ≥ 8 && Reactant.XLA.runtime() isa Val{:IFRT}
        mesh = Sharding.Mesh(reshape(0:7, 2, 4), (:x, :y))
        sharding = Sharding.NamedSharding(mesh, (:x, :y))

        decoder = Reactant.TestUtils.construct_test_array(Float32, 32, 128)
        r = Reactant.TestUtils.construct_test_array(Float32, 128, 16)

        m_ra_sharded = MyModel(Reactant.to_rarray(decoder; sharding))
        r_ra_sharded = Reactant.to_rarray(r; sharding)

        m_ra = MyModel(Reactant.to_rarray(decoder))
        r_ra = Reactant.to_rarray(r)

        loss_fn(m, r) = sum(abs2, m(r))

        gr_sharded = @jit Enzyme.gradient(
            Reverse, Const(loss_fn), m_ra_sharded, r_ra_sharded
        )
        gr = @jit Enzyme.gradient(Reverse, Const(loss_fn), m_ra, r_ra)

        @test Array(gr_sharded[1].decoder) ≈ Array(gr[1].decoder)
        @test Array(gr_sharded[2]) ≈ Array(gr[2])
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Sharding Group" begin
    if length(Reactant.devices()) ≥ 4 && Reactant.XLA.runtime() isa Val{:IFRT}
        mesh = Sharding.Mesh(reshape(0:3, 2, 2), (:x, :y))
        sharding = Sharding.NamedSharding(mesh, (:x, :y))

        function shard_groups(x)
            y = (x' * x)[1:4, :]
            Reactant.Ops.sharding_group(x, y)
            z = y .+ x
            Reactant.Ops.sharding_group(z, y)
            return z
        end

        x = Reactant.to_rarray(
            Reactant.TestUtils.construct_test_array(Float32, 4, 128); sharding
        )

        hlo = repr(@code_hlo shard_groups(x))

        @test count("sharding_group", hlo) == 3
        @test count("group_id=0", hlo) == 3
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

@testset "Preserved args sharding check" begin
    is_single_device(x) =
        if x isa Union{ConcreteIFRTArray,ConcreteIFRTNumber}
            Reactant.XLA.IFRT.is_single_device_sharding(Reactant.XLA.sharding(x.data))
        else
            length(x.data) == 1
        end
    buffer_equals(x, y) =
        if x isa ConcreteIFRTArray
            y.data.buffer == x.data.buffer
        else
            all(((a, b),) -> a == b, zip(x.data, y.data))
        end

    if length(addressable_devices) ≥ 2
        mesh2 = Sharding.Mesh(reshape(addressable_devices[1:2], 2, 1), (:x, :y))
        sharding2 = Sharding.DimsSharding(mesh2, (1, 2), (:x, :y))
        rep2 = Sharding.Replicated(mesh2)
        data = reshape(collect(1.0:32.0), 8, 4)

        @testset "unsharded to sharded copy" begin
            w = Reactant.to_rarray(zeros(8, 4); sharding=sharding2)
            u = Reactant.to_rarray(data)
            v = Reactant.to_rarray(zeros(8, 4); sharding=sharding2)
            f!(w, u, v) = (w .+= u; v .= u; return nothing)
            @jit f!(w, u, v)
            @test Array(w) ≈ data
            @test Array(v) ≈ data
            @test !Sharding.is_sharded(u) && is_single_device(u)
            @test Sharding.is_sharded(v)
            @test Array(@jit(v .+ 1.0)) ≈ data .+ 1.0
        end

        @testset "unsharded to sharded copy before mutating source" begin
            for target_sharding in (sharding2, rep2)
                w = Reactant.to_rarray(ones(8, 4); sharding=sharding2)
                u = Reactant.to_rarray(fill(2.0, 8, 4))
                v = Reactant.to_rarray(zeros(8, 4); sharding=target_sharding)
                f!(w, u, v) = (v .= u; u .+= w; return nothing)
                @jit f!(w, u, v)
                @test Array(u) ≈ fill(3.0, 8, 4)
                @test Array(v) ≈ fill(2.0, 8, 4)
                @test !Sharding.is_sharded(u) && is_single_device(u)
                @test Sharding.is_sharded(v)
                @jit f!(w, u, v)
                @test Array(u) ≈ fill(4.0, 8, 4)
                @test Array(v) ≈ fill(3.0, 8, 4)
            end
        end

        @testset "sharded to unsharded copy" begin
            for src_sharding in (rep2, sharding2)
                w = Reactant.to_rarray(zeros(8, 4); sharding=sharding2)
                s = Reactant.to_rarray(data; sharding=src_sharding)
                v = Reactant.to_rarray(zeros(8, 4))
                f!(w, s, v) = (w .+= s; v .= s; return nothing)
                @jit f!(w, s, v)
                @test Array(w) ≈ data
                @test !Sharding.is_sharded(v) && is_single_device(v)
                @test Array(v) ≈ data
            end
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end

    if length(addressable_devices) ≥ 4
        mesh4 = Sharding.Mesh(reshape(addressable_devices[1:4], 2, 2), (:x, :y))
        s_xy = Sharding.NamedSharding(mesh4, (:x, :y))
        s_yx = Sharding.NamedSharding(mesh4, (:y, :x))
        data4 = reshape(collect(1.0:16.0), 4, 4)

        @testset "cross-sharding copy" begin
            copy_diff!(v, u) = (v .= u; return nothing)
            u = Reactant.to_rarray(data4; sharding=s_xy)
            v = Reactant.to_rarray(zeros(4, 4); sharding=s_yx)
            @jit assert_nonallocating = true copy_diff!(v, u)
            @test Array(v) ≈ data4
            @test Array(u) ≈ data4

            u2 = Reactant.to_rarray(data4; sharding=s_xy)
            v2 = Reactant.to_rarray(zeros(4, 4); sharding=s_yx)
            @jit shardy_passes = :to_mhlo_shardings copy_diff!(v2, u2)
            @test Array(v2) ≈ data4
        end

        @testset "same-sharding copy stays non-aliasing" begin
            copy_same!(v, u) = (v .= u; return nothing)
            u = Reactant.to_rarray(data4; sharding=s_xy)
            v = Reactant.to_rarray(zeros(4, 4); sharding=s_xy)
            @jit copy_same!(v, u)
            @test Array(v) ≈ data4
            @test !buffer_equals(u, v)
            @test Sharding.is_sharded(v)
        end

        @testset "output_shardings override on preserved arg" begin
            u = Reactant.to_rarray(data4; sharding=s_xy)
            id_fn(x) = return x
            compiled = Reactant.Compiler.compile(
                id_fn, (u,); output_shardings=Dict(1 => s_yx)
            )
            res = compiled(u)
            @test Array(res) ≈ data4
            res_hlo = Sharding.HloSharding(res.sharding, size(res)).hlo_sharding
            expected_hlo = Sharding.HloSharding(s_yx, size(res)).hlo_sharding
            @test Reactant.XLA.isequal_ignoring_metadata(res_hlo, expected_hlo)
        end
    else
        @warn "Not enough addressable devices to run sharding tests"
    end
end

#=
# FIXME: This is commented out since it causes a segfault currently
@testset "InterpolateArray" begin
    if Reactant.XLA.runtime() isa Val{:IFRT}
        N = min((length(Reactant.devices()) ÷ 2) * 2, 1)

        # Use 1 device if only 1 is available, or 2 if available to test actual sharding
        if length(addressable_devices) == 1
            mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], 1, 1), (:x,))
            sharding = Sharding.NamedSharding(mesh, ("x", nothing, nothing))
        else
            mesh = Sharding.Mesh(reshape(Reactant.devices()[1:N], N ÷ 2, 2), (:x, "y"))
            sharding = Sharding.NamedSharding(mesh, ("x", "y", nothing))
        end
        # Source array: 2x2x2
        src = reshape(Float32[1:8;], 2, 2, 2)
        final_size = (4, 4, 4)
        # Local reference implementations
        function local_nearest(arr, fsize)
            res = Array{eltype(arr)}(undef, fsize)
            for I in CartesianIndices(fsize)
                idx = ntuple(
                    d -> clamp(
                        div(
                            2 * (I.I[d] - 1) * (size(arr, d) - 1) + fsize[d] - 1,
                            2 * (fsize[d] - 1),
                        ) + 1,
                        1,
                        size(arr, d),
                    ),
                    ndims(arr),
                )
                res[I] = arr[CartesianIndex(idx)]
            end
            return res
        end

        function local_linear(arr, fsize)
            res = Array{eltype(arr)}(undef, fsize)
            dens = ntuple(d -> fsize[d] - 1, ndims(arr))
            total_den = prod(dens)
            for I in CartesianIndices(fsize)
                sum_val = 0.0
                lows = ntuple(
                    d -> clamp(
                        div((I.I[d] - 1) * (size(arr, d) - 1), fsize[d] - 1) + 1,
                        1,
                        size(arr, d),
                    ),
                    ndims(arr),
                )
                highs = ntuple(
                    d -> clamp(
                        div(
                            (I.I[d] - 1) * (size(arr, d) - 1) + fsize[d] - 2,
                            fsize[d] - 1,
                        ) + 1,
                        1,
                        size(arr, d),
                    ),
                    ndims(arr),
                )
                rems = ntuple(
                    d -> rem((I.I[d] - 1) * (size(arr, d) - 1), fsize[d] - 1), ndims(arr)
                )

                corner_space = CartesianIndices(ntuple(_ -> 2, ndims(arr)))
                for c in corner_space
                    idx = ntuple(d -> c[d] == 1 ? lows[d] : highs[d], ndims(arr))
                    w_int = prod(
                        ntuple(d -> c[d] == 1 ? (dens[d] - rems[d]) : rems[d], ndims(arr))
                    )
                    sum_val += w_int * arr[CartesianIndex(idx)]
                end
                res[I] = sum_val / total_den
            end
            return res
        end

        # Test Nearest Neighbor
        carray_nearest = Reactant.InterpolateArray(
            src, final_size, sharding, Reactant.InterpolationType.Nearest
        )
        @test size(carray_nearest) == final_size
        @test Array(carray_nearest) ≈ local_nearest(src, final_size)
        # Test Linear
        carray_linear = Reactant.InterpolateArray(
            src, final_size, sharding, Reactant.InterpolationType.Linear
        )
        @test size(carray_linear) == final_size
        @test Array(carray_linear) ≈ local_linear(src, final_size)
    else
        @warn "Wrong backend type to run InterpolateArray tests"
    end
end
=#
