@testset "end-to-end borderline smote2 test" begin
    X, y = Imbalance.generate_imbalanced_data(
        500,
        4;
        min_sep = 0.0,
        stds = [3.0 3.0 3.0],
        class_probs = [0.25, 0.5, 0.25],
        type = "Matrix",
        rng = Imbalance.XoshiroOrMT(42),
    )
    bool_filter = Imbalance.borderline1_filter(X', y; m = 5, verbosity = 0)
    Xover, yover = borderline_smote2(
        X,
        y;
        k = 5,
        m = 5,
        ratios = 1.0,
        rng = Imbalance.XoshiroOrMT(42),
        verbosity = 0,
    )

    X1, y1 = X[bool_filter, :], y[bool_filter]
    oversampled_range = (length(y) + 1):length(yover)
    X_ex, y_ex = Xover[oversampled_range, :], yover[oversampled_range]

    same_class_count = 0
    other_class_count = 0

    for l in eachindex(y_ex)
        is_same = any(
            is_in_between(X_ex[l, :], X1[i, :], X[j, :]) && y1[i] == y[j] == y_ex[l] for
            i in 1:size(X1, 1), j in 1:size(X, 1) if X1[i, :] != X[j, :]
        )
        is_other_closer = any(
            is_in_between(X_ex[l, :], X1[i, :], X[j, :]) &&
            y1[i] == y_ex[l] &&
            y[j] != y_ex[l] &&
            sum((X_ex[l, :] .- X1[i, :]) .^ 2) <= sum((X_ex[l, :] .- X[j, :]) .^ 2) for
            i in 1:size(X1, 1), j in 1:size(X, 1)
        )
        @test is_same || is_other_closer
        same_class_count += is_same
        other_class_count += is_other_closer
    end
    @test same_class_count > 0
    @test other_class_count > 0
end

@testset "throws no borderline points and edge cases" begin
    X = [1.0 1.0; 2.0 2.0; 2.2 2.2; 4.0 4.0; 5.0 5.0; 6.0 6.0]
    y = [1, 1, 1, 1, 1, 1]
    ratios = Dict(1 => 1.3)
    @test_throws Imbalance.ERR_NO_BORDERLINE begin
        borderline_smote2(
            X,
            y;
            k = 2,
            m = 2,
            ratios,
            rng = Imbalance.XoshiroOrMT(42),
            verbosity = 0,
        )
    end
    m = -5
    @test_throws Imbalance.ERR_NONPOS_M(m) begin
        borderline_smote2(
            X,
            y;
            k = 2,
            m = m,
            ratios,
            rng = Imbalance.XoshiroOrMT(42),
            verbosity = 0,
        )
    end
    y = [1, 1, 2, 2, 1, 1]
    m = 7
    @test_logs (:warn, Imbalance.WRN_M_TOO_BIG(m, 6)) (:warn, Imbalance.WRN_NO_BORDERLINE_CLASS) begin
        borderline_smote2(
            X,
            y;
            k = 1,
            m = m,
            ratios,
            rng = Imbalance.XoshiroOrMT(42),
            verbosity = 0,
        )
    end
    # Single observation in a class
    X_single = [1.0 1.0; 1.1 1.1; 1.2 1.2; 1.3 1.3; 1.4 1.4; 1.05 1.05]
    y_single = [1, 1, 1, 1, 1, 2]
    @test_logs (:warn, Imbalance.WRN_SINGLE_OBS) begin
        borderline_smote2(
            X_single,
            y_single;
            k = 2,
            m = 2,
            ratios = Dict(2 => 1.0),
            rng = Imbalance.XoshiroOrMT(42),
            verbosity = 0,
        )
    end
end

@testset "materializer and single-table dispatch" begin
    X, y = generate_imbalanced_data(
        1000,
        2;
        min_sep = 0.0,
        class_probs = [0.2, 0.6, 0.2],
        type = "MatrixTable",
        rng = 121,
    )
    Xover, yover = borderline_smote2(
        DataFrame(X),
        y;
        ratios = Dict(0 => 1.0, 1 => 1.2, 2 => 0.9),
        rng = 121,
        verbosity = 0,
    )
    @test typeof(Xover) == DataFrame
    @test length(yover) > length(y)

    Xy, _ = generate_imbalanced_data(
        500,
        3;
        min_sep = 0.0,
        class_probs = [0.2, 0.6, 0.2],
        type = "MatrixTable",
        insert_y = 2,
        rng = 121,
    )
    Xyover = borderline_smote2(Xy, 2; ratios = 1.0, rng = 121, verbosity = 0)
    @test Imbalance.rowcount(Xyover) > Imbalance.rowcount(Xy)
end
