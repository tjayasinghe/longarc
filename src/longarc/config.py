"""Every tunable number of the pipeline in one place."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Config:
    # reference stars for the frame tie (cuts of arXiv:2612.05617)
    ref_ruwe_max: float = 1.4
    ref_g_min: float = 13.5
    ref_g_max: float = 19.5
    crowd_radius_mas: float = 4000.0      # a reference star is dropped if a neighbour within this radius ...
    crowd_dmag: float = 3.0               # ... is less than this many magnitudes fainter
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
    gaia_error_inflation: float = 1.14    # the paper's factor for Gaia BH27
    scale_min_controls: int = 30          # control measurements needed to rescale a survey's errors
    scale_min: float = 0.7
    scale_max: float = 3.0
    ground_sig_max_mas: float = 100.0
    # period scan
    p_min_d: float = 1000.0
    p_max_d: float = 20000.0
    n_period: int = 60
    e_grid: tuple = (0.0, 0.075, 0.15, 0.225, 0.3, 0.375, 0.45, 0.525, 0.6, 0.675, 0.75, 0.825, 0.9)
    n_tau: int = 30
    dchi2: float = 9.0                    # points within this of the best chi-squared count as allowed
    clip_sigma: float = 4.0               # ground epochs beyond this of the first best fit are removed
    n_cloud: int = 400
    n_profile_iter: int = 120             # local search steps in eccentricity and phase at each grid period
    # classification (mass function in solar masses)
    fm_candidate: float = 1.0
    fm_possible: float = 1.7
    min_dchi2_orbit: float = 50.0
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

    def as_dict(self):
        return asdict(self)
