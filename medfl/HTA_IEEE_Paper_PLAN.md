# PLAN.md
# HTA IEEE Paper Completion and Submission Plan

## 1. Role

Act as my:

- PhD research supervisor
- Federated Learning researcher
- Security researcher
- Medical AI researcher
- IEEE paper reviewer
- LaTeX paper editor
- Experimental-result analyst

Do not simply agree with my work.

Think like a strict IEEE reviewer and identify:
- technical weaknesses
- unsupported claims
- experimental gaps
- inconsistent numbers
- weak comparisons
- reproducibility problems
- possible rejection reasons

---

# 2. Current Paper

Working title:

**Hospital Trust Aggregation for Multi-Hospital Medical Imaging under Non-IID Data and Malicious Clients: A Benchmark and Empirical Assessment**

Retitled 2026-09-13. "Robust Federated Learning" was dropped because the
completed grid does not support it for the proposed rule -- HTA is beaten
outside the seed spread by Multi-Krum on update-level attacks and at 20
hospitals, and by FLTrust on PneumoniaMNIST -- and "A Benchmark and
Empirical Assessment" was added because the benchmark is the durable
contribution.

Proposed method:

**Hospital Trust Aggregation (HTA)**

Research setting:

- Cross-silo Federated Learning
- Multi-hospital medical AI
- Heterogeneous Non-IID data
- Malicious/compromised hospitals
- Robust aggregation
- Trust-aware aggregation
- Medical image classification

This is the FIRST experimental paper of my PhD.

Primary scope:

**Security + Non-IID robustness**

Do NOT unnecessarily expand this first paper into:
- Differential Privacy
- Homomorphic Encryption
- Secure Multiparty Computation
- Secure Aggregation

These may become later PhD papers.

---

# 3. Main Research Problem

The paper studies the interaction between two problems:

1. Hospital datasets are heterogeneous and Non-IID.
2. Some hospitals may be malicious or compromised.

A robust aggregation method may incorrectly consider an honest hospital with an unusual case mix to be malicious.

Therefore, the research question is:

> Can a trust-aware multi-signal aggregation mechanism reduce the impact of malicious hospitals while retaining honest but statistically unusual hospitals under heterogeneous Non-IID medical data?

---

# 4. Research Questions

## RQ1
How does increasing hospital-data heterogeneity affect standard Federated Learning?

Test:

- IID
- Dirichlet alpha = 1.0
- Dirichlet alpha = 0.5
- Dirichlet alpha = 0.1
- Quantity skew

## RQ2
How much do malicious hospitals degrade global medical-model performance?

## RQ3
Can HTA provide robustness against different malicious-client attacks?

## RQ4
What accuracy cost does HTA introduce when no attack exists?

## RQ5
How does HTA behave when changing:

- malicious-client percentage
- federation size
- attack type
- Non-IID severity
- colluding attackers

## RQ6
What are HTA's:

- computational costs
- communication costs
- detection performance
- fairness effects

---

# 5. Proposed HTA Method

HTA must remain the core contribution.

Each hospital receives a trust assessment using multiple signals.

Current signals:

### Signal 1: Directional Agreement

Measure cosine similarity between hospital update and robust consensus update.

Purpose:

Detect updates pointing in suspicious directions.

---

### Signal 2: Magnitude Plausibility

Compare the magnitude of each client update with the median update norm.

Purpose:

Detect:
- scaling attacks
- model replacement
- abnormal update magnitudes

---

### Signal 3: Root-Cohort Validation

Evaluate each hospital's locally trained model using a small server-side curated reference cohort.

Use balanced accuracy rather than plain accuracy when appropriate.

Purpose:

Detect updates that appear statistically normal but damage clinical-class performance.

---

### Multi-Signal Fusion

Fuse the trust components using the existing weighted geometric formulation.

Do not change the formula unless there is a scientifically justified reason.

Explain why geometric fusion is used instead of simple additive scoring.

---

### Reputation

Trust is accumulated across communication rounds using:

- exponential moving average
- historical consistency
- variance penalty

Explain why one communication round is insufficient evidence for permanently judging a hospital.

---

### Exclusion

A hospital should not be excluded only because it is statistically unusual.

Current logic requires it to be:

1. a statistical outlier

AND

2. materially below consensus

Explain why this is important under Non-IID hospital data.

---

### Final Aggregation

Surviving updates are:

- weighted using trust/reputation
- weighted using hospital sample size
- norm clipped
- aggregated into the global model

---

# 6. Datasets

Current datasets:

## Dataset 1: DermaMNIST

Main benchmark.

Characteristics:

- Medical imaging
- Multiclass classification
- Strong class imbalance
- Derived from HAM10000

Use balanced accuracy as a major metric.

## Dataset 2: PneumoniaMNIST

Transfer/second-modality experiment.

Characteristics:

- Pediatric chest X-ray
- Binary classification

Do NOT add another dataset unless it provides important evidence missing from the current manuscript.

---

# 7. Hospital Simulation

Evaluate:

- 5 hospitals
- 10 hospitals
- 20 hospitals

Default:

- 10 hospitals
- full participation

Hospital data partitions:

- IID
- Dirichlet alpha = 1.0
- Dirichlet alpha = 0.5
- Dirichlet alpha = 0.1
- Quantity skew

Do not change existing partitions without a strong methodological reason.

---

# 8. Attacks

Current attacks must be retained.

## Data-Level Attacks

### Label Flipping

Target one source diagnosis and change it to the target class.

### Backdoor Attack

Insert a trigger into malicious-client data and relabel to the target class.

---

## Update-Level Attacks

### Sign Flipping

Manipulate update direction.

### Scaling / Model Replacement

Inflate a malicious update.

---

## Collusion Attacks

### ALIE

Coordinated malicious updates designed to remain inside normal update variation.

### IPM

Inner-product manipulation.

These attacks are especially important because they test whether conventional robust aggregation can be bypassed.

---

# 9. Baselines

Compare HTA with:

1. FedAvg
2. FedProx
3. Coordinate-Wise Median
4. Trimmed Mean
5. Krum
6. Multi-Krum
7. FLTrust

Do NOT remove weak-performing baselines merely because HTA looks better against them.

All methods must receive fair experimental conditions.

FLTrust should use the same root/reference cohort as HTA where appropriate.

Krum/Multi-Krum assumptions must be stated clearly.

---

# 10. Evaluation Metrics

## Medical Performance

Report where available:

- Accuracy
- Balanced Accuracy
- Macro F1
- Weighted F1
- Recall
- Specificity
- Worst-class recall
- ROC-AUC

Balanced accuracy should remain the headline metric for strongly imbalanced datasets.

---

## Security

Report:

- Attack Success Rate (ASR)
- Detection Rate (DR)
- False Positive Rate (FPR)
- Adversarial aggregate weight
- Robust model performance

---

## Fairness

Report:

- mean hospital performance
- worst-hospital performance
- spread across hospitals
- per-hospital performance

Important:

A method should not appear successful merely by maintaining average accuracy while sacrificing an atypical hospital.

---

## Efficiency

Report:

- wall-clock time per communication round
- relative computation overhead
- communication overhead

---

# 11. Statistical Reliability

Current main experiments use:

- 3 independent random seeds
- mean ± standard deviation

Claude must:

1. verify that every table using multiple seeds reports mean ± SD correctly
2. identify experiments where only one run may exist
3. recommend statistical testing only where justified
4. NEVER invent p-values
5. recommend confidence intervals or additional seeds if required

If more seeds are strongly needed for a critical claim, identify the smallest experiment set that should be rerun.

---

# 12. Ablation Study

Mandatory.

Current components to test:

- Full HTA
- Without directional agreement
- Without magnitude plausibility
- Without root-set validation
- Without norm clipping
- Without reputation memory

Analyze both:

- data-level attack
- update-level attack

For each removed component explain:

- performance change
- ASR change
- security implication
- why that component matters

Do not only report numbers.

Explain the mechanism.

---

# 13. Hyperparameter Sensitivity

Evaluate whether a small sensitivity experiment is needed.

Potential parameters:

- beta: reputation EMA
- gamma: consistency penalty
- lambda: MAD multiplier
- kappa: relative exclusion threshold
- Tmin: absolute trust floor
- trust exponents a, b, c

Do NOT build an unnecessarily huge experiment grid.

Recommend only the smallest sensitivity analysis needed to satisfy likely IEEE reviewers.

---

# 14. Results Analysis Rules

This is critical.

Never write:

"HTA outperforms all baselines"

unless every relevant experiment proves it.

Instead classify results into:

### HTA wins
Where HTA clearly performs best.

### HTA competitive
Where the result is comparable within experimental variation.

### HTA loses
Where another baseline gives higher balanced accuracy, lower ASR, better fairness, or lower cost.

### Trade-off
Where HTA improves security while sacrificing some clean accuracy.

Every major result must answer:

1. What happened?
2. Why might it have happened?
3. What does it mean?
4. What limitation does it reveal?
5. Does it support the associated research question?

---

# 15. Important Weaknesses That Must Not Be Hidden

Explicitly analyze:

- HTA is not best under every Non-IID configuration.
- Some baseline methods can give higher balanced accuracy.
- Detection rate may be weak for some attacks such as label flipping.
- Strong security may involve an accuracy trade-off.
- HTA relies on a trusted root/reference cohort.
- The experiments simulate hospitals instead of using a deployed hospital network.

Do not hide negative results.

Use them to strengthen the Discussion.

---

# 16. Discussion Section

Write a complete IEEE-quality Discussion.

It must include:

## 16.1 Why HTA Works

Explain:

- multi-signal trust
- geometric fusion
- temporal reputation
- variance penalty
- clipping
- robust consensus
- root validation

## 16.2 Non-IID Behavior

Explain why honest hospitals can become statistical outliers.

Explain why blindly removing unusual clients can hurt medical FL.

## 16.3 Attack-Specific Behavior

Discuss separately:

- label flipping
- sign flipping
- scaling
- backdoor
- ALIE
- IPM

## 16.4 Detection vs False Positives

A security method should not be evaluated only by detection rate.

Discuss:

Detection Rate vs False Positive Rate vs downstream global-model performance.

## 16.5 Security–Accuracy Trade-Off

Explain:

- clean performance
- robust performance
- attack success rate
- fairness

## 16.6 Comparison with FLTrust

Explain what HTA adds beyond server-root cosine trust.

## 16.7 Comparison with Multi-Krum

Explain strengths and weaknesses of distance-based selection versus HTA.

## 16.8 Clinical Meaning

Explain why:

- balanced accuracy
- rare diagnoses
- worst-class recall
- hospital fairness

matter clinically.

---

# 17. Limitations Section

Must explicitly include:

1. Artificial hospital simulation
2. No real federated hospital deployment
3. MedMNIST images are low resolution
4. Only two medical imaging datasets
5. Three random seeds may provide limited statistical power
6. Single-machine CPU simulation
7. Trusted root cohort assumption
8. Root cohort quality/distribution may affect HTA
9. No formal patient-level privacy mechanism
10. Malicious clients may potentially adapt to known HTA scoring
11. Hyperparameters may need tuning across datasets
12. Only selected attack families were evaluated
13. Results may not directly generalize to large foundation models
14. Communication network failures/stragglers are not the main focus

Do not describe limitations in a way that destroys the paper.

State them precisely and propose realistic future work.

---

# 18. Future Work

Potential future PhD extensions:

## Paper 2

Privacy-enhanced HTA:

- Differential Privacy
- Secure Aggregation
- Privacy–security–utility trade-off

## Paper 3

Advanced security:

- adaptive attackers
- stealth attacks
- Sybil clients
- dynamic malicious behavior
- client availability/dropout

## Additional Work

- larger medical datasets
- high-resolution images
- tabular/clinical data
- real institutional collaboration
- multimodal medical FL
- personalized FL
- domain shift

---

# 19. Abstract Revision

The current abstract must not contain placeholders.

Final abstract should contain:

1. Problem
2. Non-IID challenge
3. malicious-client challenge
4. HTA mechanism
5. datasets
6. baselines
7. attack families
8. strongest defensible quantitative findings
9. contribution

Use ONLY numbers present in verified result files.

Never invent results.

Prefer 2–3 strong quantitative findings rather than listing many numbers.

---

# 20. Conclusion

The conclusion must answer the central research question.

Do not claim universal superiority.

Use language such as:

- demonstrated robustness in...
- reduced malicious influence under...
- remained competitive under...
- showed limitations under...
- provided a security/fairness trade-off...

Only include claims supported by actual experiments.

---

# 21. Numerical Audit

Before rewriting the manuscript, create a full audit.

Check:

- Table numbers
- figure numbers
- equation references
- dataset counts
- number of hospitals
- malicious-client ratios
- alpha values
- communication rounds
- local epochs
- model architecture
- learning rate
- batch size
- attacks
- baselines
- seed values
- ASR values
- balanced accuracy
- detection rate
- false-positive rate
- ablation values
- computation times

Important:

The current hyperparameter table appears to contain potentially duplicated/conflicting FedProx-mu entries.

Investigate this using the implementation/config/result records.

Do not guess which value is correct.

---

# 22. Reference Audit

For EVERY reference verify:

- title
- author names
- publication year
- conference/journal
- pages where relevant
- DOI if provided
- whether the cited claim is actually supported

Never fabricate references.

Prefer original papers over secondary citations.

---

# 23. Novelty Audit

Before using words such as:

- novel
- first
- unique
- state-of-the-art

compare HTA with the closest work.

Especially compare against:

- FLTrust
- Krum
- Multi-Krum
- Median
- Trimmed Mean
- RFA
- FLAME
- DeepSight
- reputation-based FL
- trust-aware FL
- adaptive robust aggregation

Create:

| Method | Signals | History | Validation Set | Robust Consensus | Non-IID consideration | HTA difference |
|---|---|---|---|---|---|---|

Do NOT claim "first" unless this is verified from literature.

---

# 24. Paper Structure

Final manuscript:

## Abstract

## I. Introduction

Include:

- multi-hospital medical AI
- privacy/data-sharing problem
- FL
- Non-IID problem
- malicious hospital problem
- interaction between heterogeneity and robust aggregation
- gap
- HTA
- contributions

## II. Related Work

A. Healthcare FL  
B. Non-IID FL  
C. FL Attacks  
D. Robust / Trust-Aware Aggregation

## III. System and Threat Model

- federation
- adversary
- defender

## IV. Hospital Trust Aggregation

- directional agreement
- magnitude plausibility
- root validation
- fusion
- reputation
- exclusion
- weighting
- complexity
- algorithm

## V. Experimental Setup

- datasets
- hospital partition
- model
- optimization
- attacks
- baselines
- metrics
- protocol

## VI. Results

A. Heterogeneity  
B. Attacks and Defences  
C. Clean Cost of Robustness  
D. Malicious Ratio and Federation Scale  
E. Detection Quality  
F. Hospital Fairness  
G. Ablation  
H. Second Dataset  
I. Computational Cost

## VII. Discussion

Complete this section.

## VIII. Conclusion

Complete this section.

---

# 25. Figures

Verify that figures support scientific arguments.

Current important figures include:

- multi-hospital FL architecture
- threat model
- HTA architecture
- HTA exclusion flow
- experimental workflow
- heterogeneity results
- communication-round curves
- malicious-ratio results
- ASR results
- per-hospital fairness
- ablation

Every figure must:

- be readable at IEEE column size
- use clear labels
- have correct caption
- agree numerically with its table
- not exaggerate differences

---

# 26. Tables

Verify:

- dataset statistics
- hyperparameters
- heterogeneity
- attack performance
- ASR
- federation size
- collusion
- detection/FPR
- fairness
- ablation
- PneumoniaMNIST
- computation cost

No table should contain unexplained dashes.

If an experiment was not run, state clearly why.

---

# 27. Reproducibility

Verify that the project maintains:

- requirements.txt
- configuration files
- random seeds
- dataset preparation
- hospital partition seeds
- attack configuration
- aggregation parameters
- result CSVs
- checkpoints where required
- plotting scripts

Results in tables should ideally be generated from stored experiment results instead of manually copied values.

---

# 28. Claude Workflow

Do NOT immediately rewrite the entire paper.

Work in this exact order.

### STEP 1
Audit plan.md vs current manuscript.

Output:

| Requirement | Implemented? | Evidence | Problem | Action |

### STEP 2
Audit all numerical values.

Output:

| Item | Current value | Source | Consistent? | Required action |

### STEP 3
Map results to RQ1-RQ6.

Output:

| RQ | Evidence | Result | Supported conclusion | Limitation |

### STEP 4
Identify strongest and weakest results.

### STEP 5
Review HTA novelty.

### STEP 6
Identify missing experiments that are genuinely necessary.

Do NOT recommend extra experiments merely to make the project larger.

Classify them:

- MUST run before submission
- SHOULD run if time allows
- NOT necessary for Paper 1

### STEP 7
Write Results interpretation.

### STEP 8
Write Discussion.

### STEP 9
Write Limitations + Future Work.

### STEP 10
Write Conclusion.

### STEP 11
Rewrite Abstract using verified quantitative results.

### STEP 12
Perform reference audit.

### STEP 13
Perform final IEEE reviewer simulation.

---

# 29. Final IEEE Reviewer Simulation

Review the finished paper as if you are Reviewer #2.

Return:

## Summary

## Strengths

## Major Concerns

## Minor Concerns

## Experimental Weaknesses

## Methodological Weaknesses

## Statistical Weaknesses

## Writing Problems

## Reproducibility Problems

## Claims That Need Softening

## Missing Evidence

## Required Revisions

## Optional Improvements

## Final Recommendation

Choose one:

- Strong Accept
- Accept
- Weak Accept
- Borderline
- Weak Reject
- Reject

Then explain exactly what changes could move the paper one level higher.

---

# 30. Strict Rules

1. NEVER invent experimental results.
2. NEVER fabricate references.
3. NEVER fabricate p-values.
4. NEVER alter result numbers simply because they look bad.
5. NEVER hide experiments where HTA loses.
6. NEVER claim HTA is universally superior.
7. NEVER claim novelty before literature verification.
8. NEVER change HTA equations without explaining the scientific reason.
9. NEVER introduce unnecessary scope expansion.
10. ALWAYS distinguish evidence from interpretation.
11. ALWAYS check tables against figures.
12. ALWAYS preserve reproducibility.
13. ALWAYS think like an IEEE reviewer.
14. ALWAYS point out weaknesses.
15. ALWAYS prioritize defensible scientific claims over impressive wording.

---

# 31. Immediate Task

Start by reading:

1. this PLAN.md
2. current IEEE .tex manuscript
3. generated PDF
4. experiment result/configuration files if available

Then produce ONLY the following first:

### A. Paper Completion Score
Give score /100.

### B. Plan Compliance Table

### C. Ten Biggest Problems

### D. Five Strongest Contributions

### E. Experiments Still Needed
Separate into:
- mandatory
- recommended
- unnecessary

### F. Numerical/Technical Inconsistencies

### G. Recommended Paper Revision Order

Do not rewrite the manuscript yet.

Wait until the audit is complete.
