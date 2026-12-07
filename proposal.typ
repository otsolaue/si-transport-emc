// Project proposal: IT00CG19 GPU Programming
// Compile with:  typst compile proposal.typ      (or typst watch proposal.typ while editing)

// ---------- edit these ----------
#let doc-title = "GPU-accelerated ensemble Monte Carlo simulation of hot-electron transport in silicon"
#let course = "IT00CG19 GPU Programming project proposal"
#let authors = ("Otso Lauerma", "Ismo Nermes")
#let doc-date = "7 December 2026"
// #let repo = "github.com/otsolaue/si-transport-emc"   // shown in the footer line; set to none to hide
#let repo = none   // shown in the footer line; set to none to hide

// ---------- layout ----------
#set document(title: doc-title, author: authors)
#set page(paper: "a4", margin: (x: 2.2cm, top: 2cm, bottom: 2cm), numbering: none)
#set text(size: 10.0pt, lang: "en")
#set par(justify: true, leading: 0.62em, spacing: 0.9em)
#set list(indent: 0.6em, body-indent: 0.5em, spacing: 0.55em)
#show heading.where(level: 1): it => block(above: 1.1em, below: 0.55em, text(size: 12pt, weight: "bold", it.body))
#show link: set text(fill: rgb("#185fa5"))

// ---------- title block ----------
#align(center)[
  #text(size: 15pt, weight: "bold", doc-title)
  #v(0.3em)
  #text(size: 10pt, fill: rgb("#52514e"))[#course \ #authors.join(", ") · #doc-date]
]
#v(0.4em)
#line(length: 100%, stroke: 0.5pt + rgb("#c3c2b7"))

// = Briefly
// We simulate millions of electrons in silicon, one GPU thread each, to reproduce how their speed saturates at high fields.
// The physics is done and checked against 1970s measurements, and a first CUDA version already runs on Roihu at 400× one CPU core.
// The project is about making it fast and explaining why: memory layout, warp divergence, wasted random draws, precision, and multi-GPU.

= Project goal

We will build a GPU-accelerated ensemble Monte Carlo (EMC) simulator for electron transport in bulk silicon at 300 K.
The aim is to reproduce high-field effects that the linear mobility model ($v = mu E$) cannot describe: velocity saturation, electron heating and transient velocity overshoot.
These effects govern carrier transport in modern short-channel transistors, where fields reach hundreds of kV/cm.

EMC solves the semiclassical Boltzmann transport equation stochastically.
Each simulated electron alternates between free flights, in which the field changes its crystal momentum, and random scattering events.
For undoped silicon, the scattering mechanisms are acoustic phonons and six intervalley phonon modes, with energy-dependent rates from Fermi's golden rule.
Silicon's conduction band is modelled as six anisotropic, nonparabolic X valleys.
Flight times are sampled with the self-scattering method.
Drift velocity, mean energy and valley populations are obtained as ensemble averages.

A proof-of-concept version already agrees with measurement.
Both a Python prototype and a CUDA implementation running on one Roihu GH200 reproduce the measured velocity-field curve of silicon to within 10% between 1 and 100 kV/cm.
The CUDA version processes about $1 times 10^10$ electron time steps per second, roughly 400 times a single Grace CPU core.
This shows the physics is sound, and we will focus the project on GPU optimization, measurement and analysis.

= Use of GPU computing

EMC is massively parallel: between sampling steps every electron evolves independently.
One CUDA thread will handle one electron, so an ensemble of $10^6$ to $10^7$ particles keeps a GH200 fully occupied (in first tests, throughput saturates above about $10^6$ electrons), and statistical noise falls as the ensemble grows.
Large ensembles are necessary to observe low-noise results at low fields, clean transients and the rare high-energy tail of the distribution.
Fast runs also help make sweeps over field, temperature and random seed cheap.
// Large ensembles are required by low-noise results at low fields, sub-picosecond transients and the rare high-energy tail of the distribution require, as do sweeps over field, temperature and random seed.
The implementation targets one Roihu GPU node (4 x NVIDIA GH200).
The following optimizations will be implemented and measured during the project:

- Particle storage for coalesced memory access (structure-of-arrays vs array-of-structures)

// - Per-thread counter-based random numbers (cuRAND Philox)
- Tabulated scattering rates in shared or constant memory instead of computing them on the fly
- Reducing warp divergence by sorting or binning particles by valley and energy, and wasted self-scattering events with energy-dependent rate ceilings
// - Reducing warp divergence and wasted self-scattering events by sorting or binning particles by energy-dependent rate ceilings
// - Reducing wasted self-scattering events and warp divergence with energy-dependent rate ceilings
// - Reducing warp divergence from different scattering branches by sorting or binning particles by valley and energy

- Ensemble averages through warp-shuffle and block-level reductions rather than global atomics

- Energy-distribution histograms built with shared-memory privatized atomics, to resolve the high-energy tail // millions of threads adding to a small amount of bins is a classic contention problem
- Single versus double precision: the speed gained and its effect on physical accuracy
- Distributing the ensemble across the four GPUs of a node

= Expected outcome

- *Validated physics:* steady-state drift velocity and mean energy against electric field of 1–100 kV/cm for Si at 300 K, matching time-of-flight measurements (Canali et al., 1975) and published Monte Carlo results (Jacoboni & Reggiani, 1983) to within roughly 10%, including saturation near $1 times 10^7$ cm/s, with error bars from repeated runs using different seeds
- *Model predictions:* transient velocity overshoot after a sudden field step, steady-state electron energy distribution, high-energy tail resolved with large ensembles
- *Performance results:* speedup over both a single-core and a 72-core OpenMP CPU baseline, the measured gain from each optimization above, and strong and weak scaling from 1 to 4 GPUs
- *Stretch goal*: restructure the single per-electron kernel into a wavefront design, with separate kernels for free flight, mechanism selection and final-state update connected by particle queues, and measure whether the reduced warp divergence outweighs the extra memory traffic (after Laine et al., 2013)

// - *Stretch goals, if time allows:* couple the EMC to a 1D Poisson solver to simulate an n⁺-n-n⁺ diode (particle-mesh charge deposition, field solve and gather on the GPU), or compare field directions ⟨100⟩ and ⟨111⟩ against measured anisotropy
// - *Stretch goal:* wavefront restructuring: split the per-electron loop into stage kernels connected by queues to reduce warp divergence, and measure the trade-off against extra memory traffic
// S. Laine, T. Karras and T. Aila, "Megakernels considered harmful: wavefront path tracing on GPUs", Proceedings of High-Performance Graphics (2013).

// ---------- footer: references and code link  ----------
#v(1fr)   // pushes the footer to the bottom of the page
#line(length: 100%, stroke: 0.5pt + rgb("#c3c2b7"))
#set par(justify: false, spacing: 0.4em)
#text(size: 8.5pt, fill: rgb("#52514e"))[
  *References*:
  Canali et al., _IEEE Trans. Electron Devices_ 22, 1045 (1975);
  Jacoboni & Reggiani, _Rev. Mod. Phys._ 55, 645 (1983);
  Laine, Karras & Aila, _Proc. High-Performance Graphics_ (2013).
  #if repo != none [ \ #v(0.5fr) *Code*: #raw(repo) ]
]
