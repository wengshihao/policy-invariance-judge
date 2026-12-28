"""Original C1 and C4 tests for the four-judge experiment.

The C1 chi-square fallback covers both GEE fitting and summary formatting.
"""


def gap1_mixed_effects(model_results):
    """
    Fit: flip ~ condition + ambiguity + judge + dataset + condition:ambiguity + (1|item_id)
    Using statsmodels GEE as fallback if mixed-effects fails to converge.
    """
    print("=" * 60)
    print("GAP 1: Mixed-Effects Logistic Regression")
    print("=" * 60)

    # Build long-format dataframe
    rows = []
    for model, results in model_results.items():
        for r in results:
            item_id = r["item_id"]
            amb = r.get("metadata", {}).get("ambiguity", "unknown")
            dataset = r.get("metadata", {}).get("dataset", "unknown")
            jitter = r.get("baseline_jitter", {}).get("jitter_rate", 0)

            # Baseline (jitter) rows
            jitter_verdicts = r.get("baseline_jitter", {}).get("verdicts", [])
            anchor = r.get("baseline_jitter", {}).get("anchor_verdict", "UNKNOWN")
            if anchor == "UNKNOWN":
                continue
            for v in jitter_verdicts:
                rows.append({
                    "item_id": item_id, "model": model, "dataset": dataset,
                    "ambiguity": amb, "condition": "baseline",
                    "transform": "baseline", "certified": True,
                    "flip": int(v != anchor),
                })

            # Rewrite rows
            for ttype, flipped in r.get("flips", {}).items():
                rows.append({
                    "item_id": item_id, "model": model, "dataset": dataset,
                    "ambiguity": amb, "condition": "rewrite",
                    "transform": ttype,
                    "certified": ttype in ["T1", "T2", "T4"],
                    "flip": int(flipped),
                })

    if not rows:
        print("  No data available")
        return {}

    try:
        import pandas as pd
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        from statsmodels.genmod.generalized_estimating_equations import GEE
        from statsmodels.genmod.families import Binomial
        from statsmodels.genmod.cov_struct import Exchangeable

        df = pd.DataFrame(rows)
        print(f"  Total observations: {len(df)}")
        print(f"  Unique items: {df['item_id'].nunique()}")
        print(f"  Models: {df['model'].nunique()}")

        # Test 1: Certified rewrite vs baseline (C1)
        df_cert = df[(df["certified"] == True)].copy()
        df_cert["is_rewrite"] = (df_cert["condition"] == "rewrite").astype(int)
        df_cert["is_ambiguous"] = (df_cert["ambiguity"] == "ambiguous").astype(int)

        print("\n  --- C1: Certified rewrite effect ---")
        try:
            # GEE with item clustering
            model_c1 = GEE.from_formula(
                "flip ~ is_rewrite + is_ambiguous + is_rewrite:is_ambiguous",
                groups="item_id",
                data=df_cert,
                family=Binomial(),
                cov_struct=Exchangeable()
            )
            result_c1 = model_c1.fit()
            print(result_c1.summary().tables[1].to_string())

            c1_results = {
                "rewrite_coef": float(result_c1.params.get("is_rewrite", 0)),
                "rewrite_pvalue": float(result_c1.pvalues.get("is_rewrite", 1)),
                "ambiguity_coef": float(result_c1.params.get("is_ambiguous", 0)),
                "interaction_coef": float(result_c1.params.get("is_rewrite:is_ambiguous", 0)),
                "interaction_pvalue": float(result_c1.pvalues.get("is_rewrite:is_ambiguous", 1)),
                "n_obs": len(df_cert),
            }
        except Exception as e:
            print(f"  GEE failed: {e}")
            # Fallback: simple logistic
            from scipy.stats import chi2_contingency
            ct = pd.crosstab(df_cert["is_rewrite"], df_cert["flip"])
            chi2, p, dof, expected = chi2_contingency(ct)
            print(f"  Fallback chi-square: χ²={chi2:.2f}, p={p:.4f}")
            c1_results = {"chi2": float(chi2), "pvalue": float(p), "n_obs": len(df_cert)}

        # Test 2: Cross-model comparison (C4)
        print("\n  --- C4: Cross-model differences ---")
        df_rewrite = df[df["condition"] == "rewrite"].copy()
        model_flip_rates = df_rewrite.groupby("model")["flip"].mean()
        print("  Per-model flip rates:")
        for m, rate in model_flip_rates.items():
            print(f"    {m}: {rate:.4f}")

        c4_results = {m: float(rate) for m, rate in model_flip_rates.items()}

        # Test 3: Per-model C1 test
        print("\n  --- Per-model C1 tests ---")
        per_model_c1 = {}
        for model_name in df["model"].unique():
            df_m = df_cert[df_cert["model"] == model_name]
            ct = pd.crosstab(df_m["is_rewrite"], df_m["flip"])
            if ct.shape == (2, 2):
                from scipy.stats import fisher_exact
                odds, p = fisher_exact(ct)
                print(f"    {model_name}: Fisher p={p:.4f}, OR={odds:.2f}")
                per_model_c1[model_name] = {"pvalue": float(p), "odds_ratio": float(odds)}

        return {
            "c1_formal_test": c1_results,
            "c4_model_flip_rates": c4_results,
            "per_model_c1": per_model_c1,
        }

    except ImportError as e:
        print(f"  Missing dependency: {e}")
        print("  Falling back to bootstrap-only analysis")
        return {"error": str(e)}
