@testset "repeated enn equivalence and multi-step cleaning" begin
    X, y = generate_imbalanced_data(
        100,
        4;
        min_sep = 0.0,
        stds = [3.0 3.0 3.0],
        class_probs = [0.25, 0.5, 0.25],
        type = "Matrix",
        rng = 42,
    )

    # max_iter = 1 must match enn_undersample
    X1, y1 = enn_undersample(X, y; k = 3, keep_condition = "mode", min_ratios = 0.5, rng = 42)
    X2, y2 = repeated_enn_undersample(
        X,
        y;
        k = 3,
        keep_condition = "mode",
        max_iter = 1,
        min_ratios = 0.5,
        rng = 42,
    )
    @test X1 == X2
    @test y1 == y2

    # Multi-step cleaning: repeated_enn_undersample removes at least as many points as single ENN
    Xr, yr = repeated_enn_undersample(
        X,
        y;
        k = 3,
        keep_condition = "all",
        max_iter = 10,
        min_ratios = 0.01,
        rng = 42,
    )
    X_single, y_single =
        enn_undersample(X, y; k = 3, keep_condition = "all", min_ratios = 0.01, rng = 42)
    @test length(yr) <= length(y_single)

    # Crafted 1D example where iteration 1 removes 2.5 (class 2, nearest neighbor 2.7 of class 1),
    # exposing 2.0 (class 2) to be removed in iteration 2 under keep_condition="all" with k=1
    X_line = reshape([0.0, 0.1, 2.0, 2.5, 2.7, 10.0, 10.1, 10.2, 10.3], :, 1)
    y_line = [1, 1, 2, 2, 1, 2, 2, 2, 2]
    X_step1, y_step1 =
        enn_undersample(X_line, y_line; k = 1, keep_condition = "all", min_ratios = 0.01, rng = 42)
    X_step2, y_step2 = repeated_enn_undersample(
        X_line,
        y_line;
        k = 1,
        keep_condition = "all",
        max_iter = 10,
        min_ratios = 0.01,
        rng = 42,
    )
    @test length(y_step2) < length(y_step1)
end

@testset "error handling and edge cases" begin
    X = [1.0 2.0; 1.1 2.1; 2.0 3.0; 2.1 3.1]
    y = [1, 1, 2, 2]

    @test_throws Imbalance.ERR_NONPOS_MAX_ITER(0) repeated_enn_undersample(
        X,
        y;
        max_iter = 0,
        rng = 42,
    )
    @test_throws Imbalance.ERR_NONPOS_MAX_ITER(-3) repeated_enn_undersample(
        X,
        y;
        max_iter = -3,
        rng = 42,
    )
    @test_throws Imbalance.ERR_NONPOS_K(0) repeated_enn_undersample(X, y; k = 0, rng = 42)
    @test_throws Imbalance.ERR_KEEP_CONDS repeated_enn_undersample(
        X,
        y;
        keep_condition = "invalid",
        rng = 42,
    )
end

@testset "materializer and single-table dispatch" begin
    X, y = generate_imbalanced_data(
        200,
        3;
        min_sep = 0.0,
        stds = [3.0 3.0 3.0],
        class_probs = [0.25, 0.5, 0.25],
        type = "MatrixTable",
        rng = 42,
    )
    X_under, y_under =
        repeated_enn_undersample(DataFrame(X), y; k = 3, max_iter = 5, rng = 42)
    @test typeof(X_under) == DataFrame
    @test length(y_under) <= length(y)

    Xy, _ = generate_imbalanced_data(
        200,
        3;
        min_sep = 0.0,
        stds = [3.0 3.0 3.0],
        class_probs = [0.25, 0.5, 0.25],
        type = "MatrixTable",
        insert_y = 2,
        rng = 42,
    )
    Xy_under = repeated_enn_undersample(Xy, 2; k = 3, max_iter = 5, rng = 42)
    @test Imbalance.rowcount(Xy_under) <= Imbalance.rowcount(Xy)
end
