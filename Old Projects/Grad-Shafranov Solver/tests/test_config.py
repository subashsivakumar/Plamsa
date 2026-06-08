"""Tests for config.py — dataclass construction, validation, serialization."""
import json
import os
import tempfile

import numpy as np
import pytest

from gs_solver.config import (
    GSConfig,
    GridConfig,
    GeometryConfig,
    SolverConfig,
    ProfileConfig,
    debug_config,
    validation_config,
)


class TestGridConfig:
    def test_defaults(self):
        g = GridConfig()
        assert g.nr == 128
        assert g.nz == 128
        assert g.R_min == pytest.approx(3.2)
        assert g.R_max == pytest.approx(9.2)

    def test_too_few_points(self):
        with pytest.raises(AssertionError):
            GridConfig(nr=3)

    def test_R_min_positive(self):
        with pytest.raises(AssertionError):
            GridConfig(R_min=-1.0)

    def test_R_range_valid(self):
        with pytest.raises(AssertionError):
            GridConfig(R_min=5.0, R_max=3.0)


class TestGeometryConfig:
    def test_defaults(self):
        g = GeometryConfig()
        assert g.R0 == pytest.approx(6.2)
        assert g.a  == pytest.approx(2.0)
        assert g.kappa == pytest.approx(1.7)
        assert g.delta == pytest.approx(0.33)

    def test_invalid_delta(self):
        with pytest.raises(AssertionError):
            GeometryConfig(delta=1.5)

    def test_invalid_delta_negative(self):
        with pytest.raises(AssertionError):
            GeometryConfig(delta=-1.1)

    def test_minor_radius_too_large(self):
        with pytest.raises(AssertionError):
            GeometryConfig(R0=2.0, a=3.0)


class TestSolverConfig:
    def test_defaults(self):
        s = SolverConfig()
        assert s.max_iter == 50
        assert s.tol == pytest.approx(1e-6)
        assert s.relaxation == pytest.approx(0.5)
        assert s.mode == "production"

    def test_get_tol_modes(self):
        s = SolverConfig()
        s.mode = "debug"
        assert s.get_tol() == pytest.approx(s.tol_debug)
        s.mode = "strict"
        assert s.get_tol() == pytest.approx(s.tol_strict)
        s.mode = "production"
        assert s.get_tol() == pytest.approx(s.tol)

    def test_invalid_relaxation(self):
        with pytest.raises(AssertionError):
            SolverConfig(relaxation=1.5)

    def test_zero_relaxation(self):
        with pytest.raises(AssertionError):
            SolverConfig(relaxation=0.0)


class TestProfileConfig:
    def test_defaults(self):
        p = ProfileConfig()
        assert p.n_coeffs == 5
        assert p.enforce_positivity is True
        assert p.enforce_zero_at_boundary is True

    def test_too_few_knots(self):
        with pytest.raises(AssertionError):
            ProfileConfig(n_coeffs=1)


class TestGSConfig:
    def test_default_construction(self):
        cfg = GSConfig()
        assert cfg.grid.nr == 128
        assert cfg.geometry.R0 == pytest.approx(6.2)
        assert cfg.solver.max_iter == 50
        assert cfg.profile.n_coeffs == 5
        assert cfg.physics.mu0 == pytest.approx(4 * np.pi * 1e-7)

    def test_to_dict_is_plain(self):
        cfg = GSConfig()
        d = cfg.to_dict()
        assert isinstance(d, dict)
        assert "grid" in d
        assert "geometry" in d
        assert isinstance(d["grid"]["nr"], int)

    def test_roundtrip_dict(self):
        cfg = GSConfig()
        cfg.grid.nr = 129
        cfg.geometry.kappa = 1.9
        d = cfg.to_dict()
        cfg2 = GSConfig.from_dict(d)
        assert cfg2.grid.nr == 129
        assert cfg2.geometry.kappa == pytest.approx(1.9)

    def test_roundtrip_json(self):
        cfg = GSConfig()
        cfg.solver.relaxation = 0.4
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            cfg.save_json(path)
            cfg2 = GSConfig.load_json(path)
            assert cfg2.solver.relaxation == pytest.approx(0.4)
            # Verify the JSON file is human-readable
            with open(path) as f:
                d = json.load(f)
            assert d["solver"]["relaxation"] == pytest.approx(0.4)
        finally:
            os.unlink(path)

    def test_debug_config(self):
        cfg = debug_config()
        assert cfg.grid.nr == 33
        assert cfg.grid.nz == 33
        assert cfg.solver.mode == "debug"
        assert cfg.solver.max_iter == 20

    def test_validation_config(self):
        cfg = validation_config()
        assert cfg.grid.nr == 129
        assert cfg.grid.nz == 129
        assert cfg.solver.mode == "strict"
