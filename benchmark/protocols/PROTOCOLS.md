# Protocols of the locked comparisons (English version)

The working protocols were written in Chinese and frozen before each comparison was scored. This document restates in English the rules that determined the results. It was prepared on 23 December 2026, after the results were known, and it is a condensed version, not a word-for-word translation. It leaves out file-handling and software-testing instructions. If the two differ, the frozen originals govern. Their SHA-256 hashes are in `original_documents.csv`; the originals are available from the authors.

"Locked" means fixed internally before scoring. No protocol was deposited in a public registry. Success criteria, dates, code versions and results are in S1 Table of the article; the numbering 1–11 below is the same. Several decisions were made with earlier results known. These are listed in S1b of that table and are repeated here where they shaped a rule.

## Terms

| Term here | Name in the code | Meaning |
|---|---|---|
| Lookup, known division times | `L0` | For each named cell, a normal distribution with the training mean and covariance at the matching point of the cell cycle |
| Causal lookup | `L0_causal` | The same, but without the division times of the evaluated embryo |
| Correlated lookup | `L0_corr` | Causal lookup in which nearby cells deviate together |
| Correlated lookup with linear pattern | `L0_joint` | Adds an embryo-wide linear pattern of deviation |
| Samples from real embryos | `R` | Training embryos used as samples |
| Learned model | `c60` | Flow-matching model of movement with a learned division step |
| Free motion | `N` | Average training velocities and sampled divisions, no interaction |
| Projection | `S` | Free motion plus one push-apart step per frame |
| Force model | `P` | Free motion plus repulsion and short-range attraction |
| Feedback | `F` | Free motion plus a pull towards the centre of the predicted cell |
| Local score | local P3 | Fair energy score on edges between neighbours |
| All-cell score | full-vector P3 | Fair energy score on the whole layout |

## Rules shared by comparisons 1–7

**Coordinates and time.** Time zero is the last frame with ABa, ABp, EMS and P2 all present. The body axes are defined at that stage. Stages are 10, 20, …, 200 min; at each stage the nearest frame is used if it lies within a set tolerance (0.7 min; 0.75 min for CMap). Positions are centred on the mean of all nuclei in the frame. No embryo is reflected or stretched in time.

**Handedness.** For ABar/ABal and ABpr/ABpl, the left–right difference (right minus left) in the first frame containing both cells must be finite and above zero.

**Graph and scale.** The graph joins each nucleus to its six nearest neighbours in the average training layout at that stage. The normalising scale is the median root-mean-square distance between pairs of training embryos.

**Local score.** For each edge, the fair energy score compares the sampled relative positions with the observed one. Scores are averaged over edges and then over stages with equal weight.

**Paired comparison.** Both lookups use the same random seeds within an embryo and block. The difference is tested idea minus control. It is averaged over blocks for each embryo and then over embryos. "Lower" counts embryos with an average difference below zero; exactly zero does not count.

**Correlated lookup.** The standardised deviation of cell *c* is √(1 − *a*)·ε + √*a*·*u*. The part ε is independent between cells. The part *u* has correlation exp(−*d*/ℓ), where *d* is the distance between the average mid-cycle positions of two cells. Cells never seen in training receive only the independent part. The average position and spread of each cell before centring do not change.

- ℓ is chosen from 8, 12, 16, 24, 32, 48, 64 and 96 µm, and one share *a* per stage from 0, 0.01, …, 0.90.
- They are fitted only to training embryos, by least squares between observed and expected products of standardised deviations over all pairs of cells. The expected products pass through the same centring as the data. Stages have equal weight when ℓ is chosen. Ties take the smaller value.
- The best value may lie at the end of the grid. This is reported and the grid is not extended.

**Outcomes.** "Met" requires every listed condition. "Not met" is a mean difference at or above the failure limit (zero unless stated otherwise). Anything between is "intermediate". Runs can also end as "incomplete" (too few eligible embryos) or "not computable" (a technical failure). Neither may be repaired by removing embryos, changing seeds or running again.

## 1. Learned model against the lookup with known division times

- **Data.** 17 CShaper embryos in 17 splits. In each split one embryo is set aside, 13 are used for fitting and three are scored, giving 51 evaluations. Embryos are scored between one and six times.
- **Model.** One configuration, frozen after cross-validation on 13 embryos. Movement and division networks are retrained in every split. There is no further selection.
- **Samples.** 32 per embryo in each of two blocks for the learned model, 32 in one block for the lookup. The use of the two development blocks was decided after a preview of the first split.
- **Criterion.** Average local score no higher than that of the lookup, together with limits on position error, nuclei outside a reference ellipsoid, crowding and coverage. The last three limits come from samples of real embryos in the same 51 evaluations: the 95th percentile for the first two, and the 5th percentile plus 0.054 for coverage.
- **Interval.** The 95% interval resamples the 17 embryos 10,000 times, taking all evaluations of an embryo together. It does not include uncertainty from refitting.
- **Stopping.** Missing or duplicated evaluations or non-finite values make the comparison not computable.

## 2. Internal probe of the correlated lookup

- **Data.** 13 CShaper embryos in three folds, both lookups fitted to the other two folds. 16 samples in each of two blocks.
- **Status.** A development signal. The embryos had been used many times, and the form of the model was chosen after looking at them. Success would justify further tests and nothing more.
- **Main version.** The exponential correlation described above. A purely linear pattern and versions with increased spread were run as descriptions and could not replace it.

## 3. Correlated lookup with an added linear pattern

- **Question.** Whether giving part of the shared deviation to an embryo-wide linear pattern lowers the local score further. The control is the correlated lookup of comparison 2.
- **Fit.** ℓ stays at the value of comparison 2. The two shares of each stage are chosen together on a grid with step 0.02 and a sum of at most 0.90. The linear share is zero at stages where any training embryo has fewer than 12 usable cells.
- **Samples.** 16 in each of four blocks; two blocks were those of comparison 2.
- **Alternative version.** A one-parameter mixture was run as a description and could not replace the main version.

## 4. External test: Li et al. compressed embryos

- **Question.** Whether the correlated lookup fitted to 13 CShaper embryos has a lower local score than the causal lookup fitted to the same embryos, in embryos from another source.
- **Frozen fit.** Both lookups were fitted once to all 13 embryos and saved before any evaluation coordinate was read. The fitted length was 12 µm. The scale is that of CShaper.
- **Data.** 21 evaluation embryos. One more embryo ends at 197.5 min and enters a description only. Six open embryos are used for checks of the software and for descriptions. Voxels are 0.22 × 0.22 × 1.00 µm and frames 1.25 min apart. Frame numbers and cell names of the evaluation embryos had been read; coordinates had not.
- **Samples.** 16 in each of four blocks.
- **Eligibility, decided before any model is run.** Axes can be defined; handedness is correct. If three or more embryos fail handedness, the test is invalid and nothing is scored. With fewer than 18 eligible embryos there is no decision. The required number of lower embryos is 15, 15, 14 or 13 for 21, 20, 19 or 18 eligible embryos.
- **Why −0.005.** It is a limit set in advance, about half of the internal effect of −0.0112. It is not a power calculation.
- **Planned descriptions.** Refitting both lookups within the Li compressed embryos in three folds; rescaling the left–right axis; 19 stages; samples from real embryos; coverage and crowding; edges between known cells only. None can change the decision.
- **One run.** The coordinates are opened once. After that the test is not repeated, whatever happens.

## 5. Within-source test: Li et al. uncompressed embryos

- **Question.** Whether the correlated lookup is better when both lookups are fitted to other embryos of the same source. This is not an external test and does not change result 4.
- **Data.** Ten embryos. Two open embryos serve only as training data; eight are scored. Each scored embryo is held out in turn and the other nine are used for fitting.
- **Removing rotation about the long axis.** Uncompressed embryos can turn about this axis. At each stage a template is built from the training embryos by repeated averaging: each training embryo is aligned to the average of the others, and all angles are updated together until no angle changes by 0.01° or more (at most 50 rounds). A cell enters the template if at least half of the training embryos have it. Angles are interpolated linearly in time between stages, starting from zero at time zero. The held-out embryo is aligned to the final template by one rotation per stage and contributes nothing to the template. Samples are not rotated. There is no reflection or scaling.
- **Samples.** 16 in each of four blocks.
- **Eligibility.** Axes, handedness and all 20 stages. At least seven eligible embryos are needed, and the required number of lower embryos stays at seven.
- **Checks before opening.** Recovery of known rotations within 0.1°. In 20 simulated data sets without correlation, at most two may meet the criteria and the average bias must not exceed the limit of −0.002. Five data sets with correlation were reported without a requirement. The results are in S1c.
- **Planned descriptions.** Rotating the samples as well; no removal of rotation; excluding nuclei in the top optical plane.

## 6. Within-source test: CMap wild-type embryos

- **Question.** As in 5, in embryos from another laboratory and another imaging and tracking procedure. It repeats the idea and not the exact protocol: the limit is in µm and embryos are held out in groups.
- **Data.** Eight wild-type embryos, scored. Four mutants are used only to check the reading software. Positions are voxel indices multiplied by 0.18 µm. Each embryo has its own frame interval.
- **Rows used.** Rows without coordinates and rows with names that are not valid cell names are left out. Rows with coordinates are kept whatever their note says. Before opening, only names, notes, and whether a coordinate cell was empty could be read.
- **Folds.** All embryos of an imaging group are held out together. The remaining embryos are used for fitting and for the rotation template, which is built as in 5.
- **Score.** Local score in µm. The limit of −0.020 µm is about half of the effect in the Li uncompressed embryos in µm (−0.040).
- **Samples.** 16 in each of four blocks.
- **Eligibility.** As in 5. With seven eligible embryos all seven would have to be lower.
- **Checks before opening.** Recovery of known rotations within 0.1°. In 20 simulated data sets without correlation, at most one may meet the criteria. In 20 data sets built by placing the Li uncompressed embryos on the frames, cell lists and groups of CMap, at least 16 must meet them.
- **Version 1** formed five groups from equal frame intervals. One fold had five training embryos. Only 7 of 20 simulated data sets with correlation met the criteria, so the test was postponed with the coordinates unread.
- **Version 2** formed six groups from the imaging dates in the original file names, supplied by the data providers. New seeds were set before any version 2 run. Everything else, including all limits, stayed as in version 1. If either check on simulated data had failed again, the eight embryos would never have been used for a confirmatory test. 17 of 20 met the criteria and the test was run once.
- **What was known.** The grouping was chosen after the version 1 checks and before any wild-type coordinate was read. The providers did not confirm the groups one by one. Joining two consecutive dates would give five groups and would also avoid a fold with five training embryos; the two readings were not both tried.

## 7. Within-source test: Zenodo embryos (not run)

- **Data.** 50 compressed wild-type embryos in 11 imaging batches: five open and 45 for evaluation. The coordinates of the 45 have not been read.
- **Plan.** Batches held out in turn; 17 stages from 10 to 170 min, because manual checking of the tracks ends earlier than in the other sources; 16 samples in each of four blocks; score in µm; no removal of rotation.
- **Criterion.** As in S1a. It also counts batches, so that one large batch cannot decide the result.
- **Checks on simulated data.** None of ten data sets without correlation met the criteria, and none of five with correlation did. The second check carried no requirement. The authors decided not to open the data, because the test showed too little sensitivity in simulation.

## 8. Force model against projection

- **Setting.** Each of the 17 CShaper embryos is held out in turn. A simulation starts from its nuclei in the last four-cell frame and runs to the first frame with at least 50 nuclei without being reset. The model is told of each division when it happens. It never receives later coordinates, the number of future divisions or the final frame.
- **Shared motion.** Every nucleus moves at the average velocity of its name in the training embryos. If fewer than five training embryos have the name, averages of related cells are used. Direction and distance of the daughters are sampled from the training embryos. There is no other noise. All models use the same samples.
- **Projection.** After each frame, neighbours closer than the 10th percentile of nearest-neighbour distances at that time are pushed apart once by a fixed proportion.
- **Force model.** Eight substeps per frame. Neighbours closer than the median nearest-neighbour distance *r* repel in proportion to the gap. Between *r* and 1.6 *r* they attract, with a force that falls to zero at 1.6 *r*. The displacement per substep is capped. The two strengths are at least zero, have an upper limit, and are fitted in each split by weighted least squares to the training steps without divisions. They were not computed or viewed before the lock.
- **Newborn sisters** do not act on each other in the frame of their birth.
- **Endpoint.** Two frames per embryo: the lower median frame among those with 24 to 49 nuclei (26–28 nuclei in these embryos) and the first with at least 44. Edges come from the six-nearest-neighbour graph of the training embryos and must be present in at least five of them. The score is divided by half the average distance between training embryos and averaged over the two frames. 32 samples.
- **Order of decision.** (i) Missing or invalid output, or a spread ratio below 0.5 in the projection: no decision. (ii) Ratio below 0.5 in the force model: rejected. (iii) One-sided 95% upper bound of the mean difference below zero: supported. (iv) Otherwise: no gain shown. Equivalence is never claimed.
- **Spread ratio.** Average distance between samples divided by average distance from samples to the observation, each divided by the scale and averaged over embryos and frames first. The limit of 0.5 was fixed before any value was seen. Samples made of real training embryos gave 0.995.
- **Upper bound.** 95th percentile of 10,000 means over resampled embryos.
- **Limits stated in advance.** The two models differ in range, attraction, fitted strength and time step together, so a difference cannot be assigned to one of them. Contacts between cells are not tested. This endpoint replaced one based on contacts, which had proved too poorly measured.
- **Amendment before the run.** When the two columns of the regression are numerically collinear, a coefficient whose part is within rounding error is set to zero.

## 9. Partition with empty space against segmentation

- **Question.** How well cell shapes are recovered from the true centroids and volumes of the segmented cells. This is a reconstruction, not a prediction.
- **Domain.** The filled outline of the segmentation in the starting frame, sampled every 0.5 µm and expanded by 1 µm.
- **Rule.** A grid point goes to the cell with the smallest squared distance minus weight, if that value is zero or less, and otherwise stays empty. Weights are adjusted for at most 300 rounds until every cell is within 2% of its volume.
- **Lagging divisions.** If the segmentation still shows a mother after her nucleus has divided, the two daughter nuclei share her volume. They take part in the partition, but the pair is not scored as one of the cells.
- **Frames.** 44 frames in three stages: 10 at 4–11 nuclei and 17 each at 12–23 and 24–49.
- **Criterion.** At each stage, the median over frames of the median Dice of the cells must be at least 0.85, and all 44 frames must converge. The value 0.85 is an engineering limit.
- **Descriptions.** Nuclei in place of centroids, predicted volumes, a nearly convex domain, and no empty space.

## 10. Occupied space against segmentation

- **Question.** Whether one fixed rule can tell which points of the embryo are occupied by any cell.
- **Rule.** Around each centroid, a Gaussian whose width is the radius of a sphere with the volume of the cell divided by √5. The sum is ranked within the domain of comparison 9 and the highest points are kept up to the total true volume. Nothing is fitted.
- **Frames.** 51 new frames, one per embryo and stage, chosen by a fixed rule before scoring, at least three frames after the start and at least three frames from any frame already examined.
- **Criterion.** Median Dice at least 0.94 at each stage and valid output in all 51 frames. The value was derived from the overlap reached inside the true outline (about 0.92) and the 0.85 required in comparison 9.
- **Consequence.** Only success would have allowed the next step, a partition inside the predicted space. No second rule was to be tried.

## 11. Shape feedback against no feedback

- **Setting.** As in 8, with free motion as the control. The scores of the control and results 9 and 10 were known when this comparison was designed. Nothing of the feedback model was run on real embryos before the lock.
- **Feedback.** At the start of each frame, the partition of comparison 9 is computed from the simulated nuclei. During the frame each nucleus moves towards the centre of its region at rate κ. A cell without a region gets no feedback. Newborn daughters receive it from the next frame.
- **Volumes.** They start from the segmentation of the first frame. Each mother's volume is divided by the median share in the training embryos, or equally if fewer than three have a value.
- **Fit of κ.** One value per split, by weighted least squares on the training steps without divisions; at least zero and at most half the gap per frame.
- **Endpoint, samples and bound.** As in 8. The control is generated again from its original seeds and must reproduce its earlier scores.
- **Order of decision.** (i) Missing output, failure to reproduce the control, or a spread ratio below 0.5 in the control: no decision. (ii) Ratio below 0.5 with feedback: rejected. (iii) Upper bound below zero: supported. (iv) Otherwise: no gain shown.
- **Solver.** If the partition does not converge, the last assignment is used and counted. If the volumes do not fit in the domain, the simulation fails.
- **Required statement.** Any report must say that the partition did not reach its own limit (Dice about 0.83 with centroids and 0.77–0.81 with nuclei) and that the rule for occupied space also failed.
- **Two amendments before the run** narrowed which program parts could read which files. They changed no method, endpoint or criterion.

## Random seeds

| Comparison | Seeds |
|---|---|
| 1 | base seed 20261130 with split and configuration offsets for training; sampling blocks 13 and 16; bootstrap 20261290 |
| 2, 3 | sampling blocks 2 and 3; blocks 2, 3, 7 and 8 |
| 4 | base 20261209, blocks 10–13 |
| 5 | base 20261212, blocks 10–13; simulated data 20261300–20261325 |
| 6, version 1 | base 20261501; simulated data 20261510–20261555 |
| 6, version 2 | base 20261701, blocks 10–13; simulated data 20261710, 20261711–20261730, 20261731–20261750 and 20261751–20261755 |
| 7 | base 20261401 (not used on real data); simulated data 20261411–20261425 |
| 8, 11 | 20261214, combined with sample number, embryo, division and purpose; the same value for resampling |
