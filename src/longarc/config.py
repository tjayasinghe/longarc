"""Every tunable number of the pipeline in one place."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields


def _tuples(v):
    """Lists, also nested ones, as the tuples that ``Config`` holds: JSON knows only lists."""
    return tuple(_tuples(x) for x in v) if isinstance(v, (list, tuple)) else v


@dataclass(frozen=True)
class Config:
    # reference stars for the frame tie (cuts of arXiv:2612.05617)
    ref_ruwe_max: float = 1.4
    ref_g_min: float = 13.5
    ref_g_max: float = 19.5
    crowd_radius_mas: float = 4000.0      # a reference star is dropped if a neighbour within this radius ...
    crowd_dmag: float = 3.0               # ... is less than this many magnitudes fainter
    vet_crowd_dmag: float = 4.0           # vetting warns of a neighbour within crowd_radius_mas less than this many magnitudes fainter
                                          # (one 3.2 mag fainter at 2.2 arcsec pulled catalogue positions by 13 and 19 mas)
    crowd_far_radius_mas: float = 6000.0  # vetting also warns of a star within this radius ...
    crowd_far_dmag: float = 1.0           # ... that is less than this many magnitudes fainter (Gaia BH27: 5.4 arcsec, equal brightness, 8 mas pull in Pan-STARRS1)
    control_dmag: float = 0.7             # control stars: within this of the target's G, held out of the frame
    control_max: int = 30
    local_scale_arcsec: float = 90.0      # Gaussian weight of reference stars about the target
    local_min_refs: int = 40              # ... applied only where the field has at least this many
    match_ref_mas: float = 500.0
    match_target_mas: float = 1200.0
    frame_model: str = "linear"           # "gp" also removes a smooth turbulence field from each exposure
    gp_min_refs: int = 25
    gp_max_refs: int = 150                # nearest reference stars that build the field
    gp_lengths_arcsec: tuple = (15.0, 30.0, 60.0, 120.0, 240.0)
    gp_fractions: tuple = (0.2, 0.4, 0.6, 0.8, 0.95)
    # which surveys enter the fit; the extra ones are opt-in: ("ptf", "tmass", "urat1", "ucac4", "nsc")
    surveys: tuple = ("ps1", "sdss", "ztf")
    extra_surveys: tuple = ()
    # weights
    gaia_error_inflation: float | None = None      # factor on the errors of Gaia's transits, which are a little too small ...
                                          # (None: 1.05, and more for stars brighter than G = 15, see ``pipeline.gaia_error_factor``)
    parallax_bias: float | None = -0.058  # mas; zero point taken off a Gaia parallax where the archive's own estimate for the star is not at
                                          # hand (its usual value for faint stars, arXiv:2612.30798); None: parallaxes as Gaia gives them
    scale_min_controls: int = 30          # control measurements needed to rescale a survey's errors
    scale_min: float = 0.7
    scale_max: float = 3.0
    ground_sig_max_mas: float = 100.0
    exposure_inflate_p: float | None = 0.01        # a survey exposure whose control stars scatter as chance gives less often than this gets its errors
                                          # raised to match: they and the target are shifted together (None: none does)
    # period scan
    p_min_d: float | None = None          # orbits are looked for from this period on (None: 10 d, or 1 d for a star nearer than 500 pc) ...
    p_max_d: float = 20000.0              # ... up to this one
    p_grid_d: float = 1000.0              # from here on the best orbit at each of ...
    n_period: int = 60                    # ... this many periods is fitted, starting from the best of a grid in eccentricity and phase
    e_grid: tuple = (0.0, 0.075, 0.15, 0.225, 0.3, 0.375, 0.45, 0.525, 0.6, 0.675, 0.75, 0.825, 0.9)
    e_max: float = 0.99                   # no orbit is tried beyond this eccentricity
    n_tau: int = 30
    n_profile_iter: int = 60              # at most this many least-squares steps at each of those periods
    n_cloud: int = 4000                   # orbits drawn about the minima, for the allowed ranges and the percentiles
    dchi2: float = 9.0                    # points within this of the best chi-squared count as allowed
    clip_sigma: float = 4.0               # ground epochs beyond this of the first best fit are removed, and Gaia transits ...
    gaia_clip_max: int = 3                # ... beyond this of Gaia's own best orbit, unless they are more than this many (0: none are)
    night_clip_max: int = 3               # a survey night whose shared error the best orbit bends to follow is left out, up to this many (0: none is)
    survey_offset: bool = True            # give each survey a free offset from the Gaia frame for the target, with a prior ...
    offset_default: tuple = (("ps1", 3.5), ("sdss", 3.5), ("ztf", 3.5))   # ... of this width per coordinate (mas) unless measured:
    offset_min_stars: int = 15            # ... the control stars of the field set it when at least this many ...
    offset_min_epochs: int = 12           # ... have this many exposures each
    offset_max_mas: float = 10.0
    set_inflate_p: float | None = 0.01    # a data set whose scatter about the best orbit chance gives less often than this ...
    set_inflate_min_points: int = 20      # ... and that has at least this many values gets its errors raised to match, ...
    set_inflate_max: float = 3.0          # ... by at most this factor (None for set_inflate_p: never)
    n_allowed_keep: int = 300             # allowed solutions kept per scan for forecasts
    # classification (mass function in solar masses)
    fm_candidate: float = 1.0
    fm_possible: float = 1.7
    min_dchi2_orbit: float = 50.0         # gain over a single star that an orbit must have; more below 1000 d (``periodscan.needed_gain``)
    min_dof: int = 10                     # astrometric values a fit must have beyond its free parameters to be classed at all
    orbit_scatter_max: float | None = 3.0          # an orbit about which Gaia's transits scatter by more than this many times their errors is none ...
    scan_angle_min: float | None = 10.0   # ... nor is one below 1000 d that beats a signal tied to the scan angle by less than this in BIC
    # radial velocities (rvdata.py fetches them, joint.py fits them)
    use_rv: bool = True
    rv_min_points: int = 3                # fewer usable velocities than this are not fitted
    rv_sig_max: float = 150.0             # km/s; a velocity less certain than this carries nothing
    rv_zp_sigma: float = 2.0              # km/s; zero-point uncertainty of an instrument that states none
    rv_error_scale: tuple = ()            # ((instrument, factor), ...) on the quoted errors; rvdata supplies defaults
    rv_error_floor: tuple = ()            # ((instrument, km/s), ...) added in quadrature
    rv_drop: tuple = ()                   # instruments to leave out
    rv_teff_max: float | None = 7000.0    # Gaia RVS transit velocities of hotter stars are not used (None: use all)
    rv_clip_sigma: float = 4.5            # velocities further than this from the best joint orbit are left out (at most a tenth)
    rv_jitter_p: float | None = 0.01      # a scatter common to all velocities joins their errors where it makes positions and velocities more
                                          # likely than chance does this often (None: the rule of 0.2.0, in the next three lines)
    rv_inflate_min_points: int = 8        # with at least this many velocities (needed to leave one out as well) ...
    rv_inflate_p: float = 0.01            # ... whose chi-squared at the best joint orbit chance gives less often than this,
    rv_inflate_max: float = 5.0           # the velocity errors grow (by at most this factor) until the orbit fits them
    # errors shared by the exposures of a season (ZTF: about 2 mas, arXiv:2612.05617 appendix A.6)
    season_floor: bool = True
    season_min_exposures: int = 8         # per star, band and season, for a seasonal mean to count
    season_min_cells: int = 20            # seasonal means needed to measure a floor
    season_floor_max_mas: float = 15.0
    # mas; kept where the control stars cannot measure the floor.  Pan-STARRS1: seasonal means of control stars in 17
    # fields scattered 1.18 times their errors (bands taken together), which 2.7 mas per season accounts for
    season_floor_default: tuple = (("ztf", 2.0), ("ptf", 2.0), ("ps1", 2.7))
    season_pool_bands: tuple = ("ps1",)   # surveys whose seasonal error is shared by all bands (few exposures per band)
    # surveys whose frame tie carries an offset linear in Gaia colour, counted from the target's colour
    colour_terms: tuple = ()
    # image-level astrometry (imaging.py): surveys whose positions come from the images when measurements exist
    image_surveys: tuple = ()
    image_chi2_inflate: bool = True       # image positions of a target that fits the PSF badly get larger errors ...
    image_chi2_inflate_max: float = 100.0 # ... by the square root of its chi-squared over that of stars of its flux, up to this ratio
    # downloads
    cone_radius_deg: float = 0.0917
    sdss_radius_deg: float = 0.0834
    ps1_radius_deg: float = 0.075
    ps1_min_radius_deg: float = 0.03
    ps1_target_rows: int = 250000         # the Pan-STARRS1 cone shrinks in crowded fields to stay near this
    ps1_max_pages: int = 8
    ps1_min_flux_jy: float = 3e-5
    ztf_per_target: int = 300             # exposures, spread over 30-day bins, best seeing first
    ztf_threads: int = 4                  # per target; see archives.set_irsa_connections for the cap over all targets
    irsa_connections: int = 6             # ZTF catalogue downloads open at once, over all targets of a run
    ztf_tries: int = 7                    # per exposure; waits of 1, 2, 4 ... 30 s while the server says it is busy
    ztf_cone_deg: float = 0.0945
    ztf_max_seeing: float = 3.0

    def as_dict(self) -> dict:
        """The settings as plain JSON values, to be stored with a result."""
        return json.loads(json.dumps(asdict(self), default=lambda v: v.tolist()))      # NumPy numbers and arrays have tolist

    @classmethod
    def from_dict(cls, d: dict) -> Config:
        """The settings that ``as_dict`` gave.

        A name this version does not know is ignored and one that is absent takes its default, so that a result of
        another version can still be read.
        """
        names = {f.name for f in fields(cls)}
        return cls(**{k: _tuples(v) for k, v in d.items() if k in names})
