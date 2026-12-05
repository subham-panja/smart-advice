from main_orchestrator import compute_dynamic_max_positions


def test_dynamic_max_positions_disabled_uses_static():
    risk_cfg = {"max_positions": 12, "dynamic_max_positions": {"enabled": False}}
    assert compute_dynamic_max_positions(risk_cfg, 10_000_000) == 12


def test_dynamic_max_positions_missing_uses_default_15():
    assert compute_dynamic_max_positions({}, 10_000_000) == 15


def test_dynamic_max_positions_scales_with_equity():
    risk_cfg = {
        "max_positions": 15,
        "dynamic_max_positions": {
            "enabled": True,
            "min_capital_per_trade": 250_000,
            "min_positions": 3,
            "hard_cap": 20,
        },
    }
    assert compute_dynamic_max_positions(risk_cfg, 2_000_000) == 8


def test_dynamic_max_positions_respects_floor_and_cap():
    risk_cfg = {
        "dynamic_max_positions": {
            "enabled": True,
            "min_capital_per_trade": 250_000,
            "min_positions": 3,
            "hard_cap": 20,
        }
    }
    assert compute_dynamic_max_positions(risk_cfg, 100_000) == 3
    assert compute_dynamic_max_positions(risk_cfg, 10_000_000) == 20
