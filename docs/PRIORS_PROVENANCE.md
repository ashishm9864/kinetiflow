# Where the model's physical constants come from (Table 2)

Written 6 Nov 2026 on branch `ns1-series`. It covers every row of Table 2 in the IRIS 2026 paper ("Physical priors and trainable components of the model"). These are the values that `src/priors.py::production_values()` freezes into every v1 checkpoint.

- The v1 values were collected in `docs/hCG_LFA_parameters_report.md` and `docs/parameters.csv`. That report is now marked as superseded. It is kept unchanged, apart from a header, because the paper cites it.
- Rows for the NS1 model (v2) are added when they exist: k_w after item 7, binding constants and molar mass after item 8.

**Names.** In this file, **v1** means the hCG-based model in the IRIS paper, and **v2** means the NS1 model being built now. The old report's own header says "KinetiFlow-CP v2". That label comes from earlier internal numbering and refers to the v1 model here.

## How to read this

- **Measured on** says which molecule or system the number really comes from. Several v1 numbers were never measured on hCG, and some were never measured at all.
- **Checked 6 Nov** says what I verified myself:
  - "DOI checked": the DOI resolves to the paper named (CrossRef).
  - "abstract checked": the claim matches the abstract on PubMed.
  - "not verified": I did not see the number in the source.

## Summary

| Symbol | Table 2 value | Measured on | Source of the number | v1 confidence | Checked 6 Nov | v2 plan |
|---|---|---|---|---|---|---|
| k_w | 0.25 mm²/s | **Nothing.** A generic flow speed for nitrocellulose times a chosen length | 0.05 mm/s (3 mm/min) × L0 = 5 mm. The 1–5 mm/min range is attributed to "typical NC membranes" and Sathishkumar 2020 | low | not verified | **Replace** with our measurement on Oscar NS1 cassettes (item 7) |
| L0 | 5 mm | Nothing (model choice) | Virtual geometry, no source | fixed | n/a | Decide in item 8 from `data/geometry.csv` |
| k_on | 2.70 × 10⁻⁵ (ng/mL)⁻¹ s⁻¹ | **Not an hCG measurement.** Generic antibody–protein SPR (order of magnitude), converted to ng/mL units with hCG's molar mass | 1 × 10⁶ M⁻¹ s⁻¹ × (10⁻⁶ / 37,000). Range 10⁵–5 × 10⁶ from Kamat & Rafique 2017 plus "IgG–antigen SPR norms" | medium | abstracts checked; neither gives 10⁶ | **Replace** with the NS1 value and NS1 molar mass from the pasted table (item 8) |
| k_off | 1.0 × 10⁻⁴ s⁻¹ | hCG–antibody, but only for the **ends of the range**. 1 × 10⁻⁴ is a round number inside it | Range 4 × 10⁻⁶–10⁻³. Low end from Murthy & Venkatesh 1996 (solid-phase ¹²⁵I-hCG). High end: no source given | medium | DOI checked; rate values not verified | **Replace** with the NS1 value from the pasted table (item 8) |
| B_max | 67 nmol/m² | **Proxy.** Antibody striping concentrations from non-hCG strips, plus an assumed accessible fraction | Cate 2021; Walker 2023. The arithmetic to 67 is not shown | low | not verified | Keep, labelled virtual, unless the pasted table gives a capacity for this kit |
| A | 5 mm² | Nothing: 5 mm strip width × 1 mm line width | Virtual geometry | low | n/a | Measured strip and line width (`data/geometry.csv`) |
| V0 | 0.05 mL | Nothing | Virtual geometry | low | n/a | The kit insert's sample volume (pre-registration Section 4 field) |
| a_p | 0.35 mm² | Nothing: 5 mm × 0.1 mm × porosity 0.7 | Virtual geometry | low | n/a | Measured width; thickness and porosity stay assumed |
| α, β | learned | Traces from the v1 simulator (hCG constants) | Trained (2 parameters) | — | n/a | Retrained on v2. The leave-one-session-out mode refits α on real sessions |
| encoder | GRU, 16 units | v1 simulator traces, 0–13.4 ng/mL hCG | Trained (1,073 parameters) | — | n/a | Retrained on v2 with v1's hyperparameters |
| g_φ | 5→64→64→2, clipped to [−4, 4] | v1 simulator traces | Trained (4,674 parameters) | — | n/a | Retrained on v2 with v1's hyperparameters |

**Bottom line.** None of the eight frozen physical values in Table 2 was measured on a strip. k_on and k_off are antibody-binding magnitudes from other systems and from hCG studies with other antibodies. k_w, L0, A, V0 and a_p are geometry chosen to make the simulator close.

That is consistent with how the paper uses them: as frozen priors for a simulation study, not as claims about a real strip. It is also the reason v2 must take k_w from our own cassettes and the binding constants from NS1 sources.

## Details, one parameter at a time

### k_w, Lucas–Washburn constant: 0.25 mm²/s

- **Derivation** (`src/priors.py`, comment above `K_WASH`): Washburn's law gives dL/dt = k_w / L, so k_w = L · dL/dt. v1 evaluates this at L = L0 = 5 mm with the speed U_FLOW = 0.05 mm/s (3 mm/min). That gives 5 × 0.05 = 0.25 mm²/s.
- **Speed range.** The 1–5 mm/min range is described in `parameters.csv` as "Washburn wicking, typical NC membranes; Sathishkumar 2020 model" ([10.1016/j.snb.2020.128756](https://doi.org/10.1016/j.snb.2020.128756)). I have not opened that paper, so I cannot say whether the range appears in it. **Not verified.**
- **Measured on:** no molecule (fluid transport) and no specific membrane. The 5 mm is a modelling choice, so the value depends on the arbitrary L0 as much as on the speed.
- **v2.** Item 7 measures k_w on our Oscar NS1 cassettes from buffer recordings. It uses the time between the front reaching the test line and reaching the background region, with distances from `data/geometry.csv`. The result is reported next to 0.25 mm²/s.

### L0, initial wetted length: 5 mm

A modelling choice that keeps Washburn's law finite at t = 0. There is no source. Item 8 decides whether v2 keeps it, from the measured distances.

### k_on, association rate: 2.70 × 10⁻⁵ (ng/mL)⁻¹ s⁻¹

- **Derivation.** The central prior is 1 × 10⁶ M⁻¹ s⁻¹, converted to ng/mL units with hCG's molar mass: 10⁶ × 10⁻⁶ / 37,000 = 2.70 × 10⁻⁵. The conversion, not the measurement, is what makes this number hCG-specific.
- **Range.** 10⁵–5 × 10⁶ M⁻¹ s⁻¹. `parameters.csv` notes that a direct hCG–antibody on-rate is "rarely tabulated" and that the range was "bracketed from IgG-antigen SPR norms + hCG-specific studies". The central value 10⁶ is a round number inside the range; the geometric mean of the range is 7 × 10⁵.
- **Sources** (according to their PubMed abstracts):
  - Kamat & Rafique 2017, *Anal Biochem* 530:75–86 ([10.1016/j.ab.2017.04.020](https://doi.org/10.1016/j.ab.2017.04.020), PMID 28465032). SPR screening of human monoclonal antibodies against four antigens of 14, 29, 38 and 48 kDa, with affinities from 130 pM to 200 nM. The abstract does not name the antigens and gives no on-rates. **Not shown to be hCG.**
  - Klonisch et al. 1996, *Eur J Immunol* 26:1897–1905 ([10.1002/eji.1830260834](https://doi.org/10.1002/eji.1830260834), PMID 8765037). **hCG** with anti-hCG monoclonal antibodies. By SPR, on-rates "did not differ appreciably" between single antibodies and synergistic pairs. This supports a shared on-rate qualitatively; the abstract gives no number.
- **Measured on:** generic antibody–protein binding, with hCG only qualitatively. Confidence: medium (v1 label). The number 10⁶ itself is **not verified** against any source.

### k_off, dissociation rate: 1.0 × 10⁻⁴ s⁻¹

- **Range.** 4 × 10⁻⁶–10⁻³ s⁻¹. The central 10⁻⁴ is a round number inside it; the geometric mean is 6 × 10⁻⁵. No source reports 10⁻⁴ for hCG.
- **Sources:**
  - Murthy & Venkatesh 1996, "Determination of kinetic parameters of epitope–paratope interaction based on solid phase binding", *J Biosci* 21(5):641–651 ([10.1007/BF02703142](https://doi.org/10.1007/BF02703142)). DOI and title checked on CrossRef; the paper is not in PubMed.
    - The v1 report takes 0.0025 and 0.00023 min⁻¹ (4.2 × 10⁻⁵ and 3.8 × 10⁻⁶ s⁻¹) from it, for solid-phase ¹²⁵I-hCG. The per-minute to per-second conversion is correct.
    - I have not seen these values in the paper. **Not verified.**
  - Ashish & Murthy 2004, *J Biosci* 29:57–66 ([10.1007/BF02702562](https://doi.org/10.1007/BF02702562), PMID 15286404). According to the PubMed abstract:
    - dissociation of **hCG** from the antibody in BIAcore was "insignificant";
    - at higher antibody concentrations the data fitted a two-step model.
    - hCG was immobilised on the chip, with the antibody in solution. That is the reverse of a test line, where the antibody is fixed and the antigen flows past.
    - The abstract gives no off-rate.
  - The upper end, 10⁻³ s⁻¹, has no cited source in the v1 report. **Not traceable.**
- **Measured on:** hCG with research antibodies, not the strip's own antibody pair, which is proprietary.

### B_max, capture capacity: 67 nmol/m²

- **Derivation.** `parameters.csv` describes it as "derived from striping concentration and assumed 1:1 accessible sites"; the range is 10–200 nmol/m², and production freezes 67.
- **Sources:** Cate et al. 2021, *ACS Omega* ([10.1021/acsomega.1c01253](https://doi.org/10.1021/acsomega.1c01253)), and Walker 2023 (no DOI in the v1 report). Both are proxy systems; `parameters.csv` says "anti-nucleocapsid". **Not verified.**
- **The arithmetic to 67 is not shown anywhere in the repository.** My own check, assuming a 150 kDa IgG with all antibody staying on a 1 mm line: 0.3–1.0 mg/mL striped at 1 µL/cm is 3–10 µg/cm², or 200–670 nmol/m² of antibody. On that reading, 67 nmol/m² assumes that about 10–33% of the striped antibody can capture.
- **Measured on:** a different assay's antibody loading, plus an assumption. Confidence: low.

### A, V0, a_p: capture area 5 mm², volume at L0 0.05 mL, pore cross-section 0.35 mm²

- `src/priors.py` labels all three "virtual geometry". They exist to close the simulator's mass balance:
  - A = 5 mm strip width × 1 mm line width;
  - a_p = 5 mm × 0.1 mm membrane thickness × porosity 0.7.
- None was measured on any strip. Confidence: low.
- **v2:**
  - strip and line width come from `data/geometry.csv` once measured;
  - V0 comes from the kit insert's sample volume, which the pre-registration records in Section 4;
  - membrane thickness and porosity stay assumed and are labelled as such.

### α, β, encoder, g_φ (trained)

- **Trained on** traces from the v1 simulator. That simulator used the hCG constants above and a concentration range of 0–13.4 ng/mL, which is 0–125 mIU/mL converted at 9.3 mIU per ng (`MIU_PER_NG_HCG`, from Partington 2018 and McDonough 2003 in the v1 report).
- The parameter counts in Table 2 match the architecture:
  - GRU, 4 inputs and 16 units: 3 × (4·16 + 16·16 + 2·16) = 1,056, plus a 17-parameter head = 1,073;
  - g_φ: 384 + 4,160 + 130 = 4,674;
  - total 2 + 1,073 + 4,674 = 5,749.
- **v2:** retrained on the v2 simulator with v1's hyperparameters (item 9).

## Constants that Table 2 implies but does not list

| Constant | Value | Where it acts | Source | Note |
|---|---|---|---|---|
| hCG molar mass | 37,000 g/mol | k_on unit conversion; the A·MW term that turns bound moles into mass in the free-analyte equation (`src/mechanistic_ode.py`, `src/synthetic.py`) | Lapthorn et al. 1994, *Nature* 369:455–461 ([10.1038/369455a0](https://doi.org/10.1038/369455a0)), crystal structure | **Not verified** that 37 kDa is stated there. For NS1 it must come from the pasted table, which has to say whether it counts the monomer or an oligomer: this changes the molar conversion several-fold |
| K_D = k_off / k_on | 10⁻¹⁰ M = 0.1 nM = 3.7 ng/mL (paper Eq. 9) | Steady state of the binding reaction | Implied by the two frozen rates | Inside the v1 report's K_D range (3 × 10⁻¹¹–10⁻⁸ M; Berger 1984, [10.1111/j.1600-0897.1984.tb00188.x](https://doi.org/10.1111/j.1600-0897.1984.tb00188.x)), but **10× below** the report's central K_D of 1 nM. K_D is not a model input, so nothing in v1 used 1 nM, but the two numbers should not be quoted together as if they agreed |
| mIU per ng | 9.3 | Sets the v1 simulator's concentration levels | Partington 2018; McDonough 2003 (v1 report) | Not needed in v2, whose levels are set in ng/mL |

Other constants in `src/priors.py` do not enter the production model:
- `U_FLOW` only explains where 0.25 came from (`K_WASH` is written as a number);
- `K_M` appears only in the identifiability analysis (`src/identifiability.py`);
- `D_HCG`, `HOOK_ONSET` and `MW_IGG_G_PER_MOL` are defined but not used.

The v1 simulator also has constants of its own (the conjugate model in `src/synthetic.py`). These are not in Table 2; the v2 versions will be documented with item 8.
