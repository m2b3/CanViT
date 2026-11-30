// Data bindings for the NeurIPS 2026 CanViT poster.
// Quantitative claims and policy colors read from /paper/latex/data_macros.json
// and /paper/exports/*.json.

#let _macros = json("/paper/latex/data_macros.json")
#let _ade = json("/paper/exports/ade20k_seg.json")
#let _rl = json("/paper/exports/learned_policies.json")
#let _pstyles = json("/paper/exports/policy_styles.json")

#let _baseline_ade(name, glimpses) = {
  let b = _ade.baselines.find(x => x.name == name and x.num_glimpses == glimpses)
  str(b.miou_pct) + "%"
}

#let policy_colors = {
  let out = (:)
  for (k, v) in _pstyles.policies { out.insert(k, v.color) }
  for (k, v) in _pstyles.learned { out.insert(k, v.color) }
  out
}

#let meta = (
  subtitle: "Toward Active-Vision Foundation Models",
  arxiv_id: "arXiv:2603.22570",
  code_url: "github.com/m2b3/CanViT",
  authors: (
    (name: "Yohaï-Eliel Berreby", aff: "1,2,4"),
    (name: "Sabrina Du", aff: "1,2,4"),
    (name: "Audrey Durand", aff: "2,3"),
    (name: "B. Suresh Krishna", aff: "1"),
  ),
  affiliations: (
    (num: "1", name: "McGill University"),
    (num: "2", name: "Mila – Quebec AI Institute"),
    (num: "3", name: "Université Laval"),
    (num: "4", name: "Lamarck Labs"),
  ),
)

#let stats = (
  ade_best_pct: _macros.adeBestMiou + "%",
  ade_single_c32_pct: _macros.adeSingleGlimpseMiou + "%",
  ade_flop_ratio: _macros.adeCheapestBeatFlopRatio + "×",
  ade_max_t: _macros.adeMaxT,
  in1k_frozen_pct: _macros.inkFrozenBest + "%",
  in1k_ft_pct: _macros.inkFinetunedBest + "%",

  // Published ImageNet-1k baseline accuracies from the cited papers (tab:active-vision-comparison)
  saccader_in1k: "75.0%",
  ame_mae_ade: _baseline_ade("AME (MAE)", 8),
  ame_setr_ade: _baseline_ade("AME (SETR)", 8),
  adaglimpse_ade: _baseline_ade("AdaGlimpse", 8),
  adaglimpse_in1k: "77.5%",
  adaptivenn_in1k: "82.2%",

  rw_grid: _macros.cSixFourCanvasGrid,
  rw_asym_gf: _macros.cSixFourAsymRwPairGf,
  rw_full_gf: _macros.cSixFourFullRwPairGf,

  pretrain_hours: _macros.pretrainHours,
  teacher_export_hours: _macros.teacherExportHours,
  rl_minutes_bound: _macros.rlMinutesBound,
  rl_glimpses_k: str(int(_rl.recipe.glimpse_budget / 1000)) + "k",
  rl_pretrain_share: _macros.rlPretrainingSharePct + "%",
  rl_last_t: _macros.rlLastT,
  rl_grid: _macros.rlGrid,
  rl_device: _macros.rlDevice.replace("~", sym.space.nobreak),
  rl_device_mem_gb: _macros.rlDeviceMemoryGB,
)

// Camera-ready funding statement (manuscript order)
#let funding_text = [
  Funded by NSERC / Financé par le CRSNG. NSERC CGRS D-613218-2026, VSRN PhD Recruitment, UNIQUE MSc and PhD Excellence, CAMBAM, McGill Physiology Childress, #box[and McGill] Faculty of Medicine and Health Sciences awards to Y.-E.B.; NSERC USRA to S.D.; Canada CIFAR AI Chair to A.D.; NSERC Discovery (RGPIN-2022-05399), Supplement (DGECR-2022-00321), Calcul Québec, and Digital Research Alliance of Canada grants to B.S.K. Additional support from #box[Lamarck Labs] (Enactant, Inc.).
]
