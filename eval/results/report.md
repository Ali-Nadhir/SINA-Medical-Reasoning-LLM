# SINA-2.0 benchmark report

Protocol: 0-shot, native Nanbeige chat template with an empty think block (`enable_thinking=False`), greedy decoding, single-letter answer. Accuracy counts invalid/truncated answers as incorrect.

## epoch2

| Dataset | n | Accuracy | 95% Wilson CI | Invalid | Accuracy (valid) |
|---|---:|---:|---:|---:|---:|
| MedQA (4-option) | 1273 | 59.2% | 56.5%–61.9% | 0.0% | 59.2% |
| MedMCQA (validation) | 4183 | 50.0% | 48.5%–51.5% | 0.1% | 50.0% |
| PubMedQA (labeled) | 1000 | 76.4% | 73.7%–78.9% | 0.0% | 76.4% |
| MMLU (test) | 14042 | 73.1% | 72.3%–73.8% | 0.1% | 73.2% |
| MedXpertQA (text) | 2450 | 14.7% | 13.3%–16.2% | 0.5% | 14.8% |

## epoch2 vs sina

| Dataset | delta | 95% bootstrap CI | McNemar p | base-only | sina-only |
|---|---:|---:|---:|---:|---:|
| MedQA (4-option) | +0.9% | +0.0% to +1.7% | 0.0708 | 10 | 21 |
| MedMCQA (validation) | -0.4% | -0.9% to +0.1% | 0.1319 | 65 | 48 |
| PubMedQA (labeled) | -0.3% | -0.9% to +0.2% | 0.4531 | 5 | 2 |
| MMLU (test) | +0.1% | -0.1% to +0.3% | 0.5495 | 108 | 118 |
| MedXpertQA (text) | -0.4% | -0.8% to +0.1% | 0.1755 | 22 | 13 |

## MedQA (4-option) by group

| Group | n | Accuracy |
|---|---:|---:|
| step1 | 679 | 58.8% |
| step2&3 | 594 | 59.8% |

## MedMCQA (validation) by group

| Group | n | Accuracy |
|---|---:|---:|
| Dental | 1318 | 44.5% |
| Surgery | 369 | 47.7% |
| Pathology | 337 | 57.9% |
| Medicine | 295 | 52.5% |
| Pharmacology | 243 | 57.2% |
| Anatomy | 234 | 48.3% |
| Pediatrics | 234 | 53.4% |
| Gynaecology & Obstetrics | 224 | 53.6% |
| Physiology | 171 | 59.6% |
| Biochemistry | 171 | 63.2% |
| Social & Preventive Medicine | 129 | 48.8% |
| Microbiology | 122 | 49.2% |
| Radiology | 69 | 53.6% |
| Forensic Medicine | 67 | 43.3% |
| Ophthalmology | 58 | 43.1% |
| ENT | 53 | 45.3% |
| Anaesthesia | 34 | 35.3% |
| Orthopaedics | 20 | 40.0% |
| Skin | 17 | 52.9% |
| Psychiatry | 16 | 31.2% |
| Unknown | 2 | 0.0% |

## MMLU (test) by group

| Group | n | Accuracy |
|---|---:|---:|
| professional_law | 1534 | 58.0% |
| moral_scenarios | 895 | 56.4% |
| miscellaneous | 783 | 82.4% |
| professional_psychology | 612 | 76.0% |
| high_school_psychology | 545 | 90.3% |
| high_school_macroeconomics | 390 | 80.0% |
| elementary_mathematics | 378 | 66.9% |
| moral_disputes | 346 | 74.9% |
| prehistory | 324 | 77.2% |
| philosophy | 311 | 77.5% |
| high_school_biology | 310 | 89.4% |
| nutrition | 306 | 81.0% |
| professional_accounting | 282 | 58.5% |
| professional_medicine | 272 | 84.6% |
| high_school_mathematics | 270 | 46.7% |
| clinical_knowledge | 265 | 80.8% |
| security_studies | 245 | 79.2% |
| high_school_microeconomics | 238 | 87.0% |
| high_school_world_history | 237 | 85.7% |
| conceptual_physics | 235 | 77.9% |
| marketing | 234 | 90.2% |
| human_aging | 223 | 73.5% |
| high_school_statistics | 216 | 70.4% |
| high_school_us_history | 204 | 87.7% |
| high_school_chemistry | 203 | 68.0% |
| sociology | 201 | 84.1% |
| high_school_geography | 198 | 85.9% |
| high_school_government_and_politics | 193 | 90.7% |
| college_medicine | 173 | 76.9% |
| world_religions | 171 | 80.7% |
| virology | 166 | 51.8% |
| high_school_european_history | 165 | 80.6% |
| logical_fallacies | 163 | 81.0% |
| astronomy | 152 | 84.9% |
| high_school_physics | 151 | 64.9% |
| electrical_engineering | 145 | 69.7% |
| college_biology | 144 | 85.4% |
| anatomy | 135 | 72.6% |
| human_sexuality | 131 | 74.0% |
| formal_logic | 126 | 61.1% |
| international_law | 121 | 78.5% |
| econometrics | 114 | 57.9% |
| machine_learning | 112 | 58.0% |
| public_relations | 110 | 70.0% |
| jurisprudence | 108 | 79.6% |
| management | 103 | 80.6% |
| college_physics | 102 | 62.7% |
| abstract_algebra | 100 | 50.0% |
| business_ethics | 100 | 73.0% |
| college_chemistry | 100 | 52.0% |
| college_computer_science | 100 | 68.0% |
| college_mathematics | 100 | 50.0% |
| computer_security | 100 | 76.0% |
| global_facts | 100 | 38.0% |
| high_school_computer_science | 100 | 86.0% |
| medical_genetics | 100 | 83.0% |
| us_foreign_policy | 100 | 89.0% |

## MedXpertQA (text) by group

| Group | n | Accuracy |
|---|---:|---:|
| Diagnosis | 1050 | 14.6% |
| Treatment | 746 | 16.1% |
| Basic Science | 654 | 13.3% |

