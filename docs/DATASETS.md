# The sources of the datasets

**Pietro Sala** — Version 1.1 · 2026-12-30

The MIT licence of this repository does not cover the rows of the datasets, which are the work of others. There
are two places with such rows:

- `ensembles/` has the samples: twenty rows of each of 33 datasets, written as `docs/SPEC.md` says;
- `train/iris.csv` is the whole of iris, for the example of the page that trains.

We took the datasets from the archive of RFxpl (`docs/PROTOCOL.md`, section 2). Its code is under the MIT licence,
and says nothing on the terms of the datasets; the paper that goes with it says that they come from the UCI Machine
Learning Repository and from PMLB. We looked for each one there, by its name, its rows and its features.

## From the UCI Machine Learning Repository

These 26 are at https://archive.ics.uci.edu, under the licence Creative Commons Attribution 4.0 International
(CC BY 4.0, https://creativecommons.org/licenses/by/4.0/). In the archive glass and wpbc have fewer rows than at
UCI, and glass2 has rows of glass with two classes.

| Here | At UCI | Authors, as given there | DOI |
|---|---|---|---|
| banknote | Banknote Authentication | V. Lohweg | 10.24432/C55P57 |
| bupa | Liver Disorders | none given | 10.24432/C54G67 |
| factors, fourier, karhunen, zernike | Multiple Features | R. Duin | 10.24432/C5HC70 |
| glass, glass2 | Glass Identification | B. German | 10.24432/C5WW2P |
| haberman | Haberman's Survival | S. Haberman | 10.24432/C5XK51 |
| iris | Iris | R. A. Fisher | 10.24432/C56C76 |
| letter | Letter Recognition | D. Slate | 10.24432/C5ZP40 |
| magic | MAGIC Gamma Telescope | R. Bock | 10.24432/C52C8B |
| new-thyroid | Thyroid Disease | R. Quinlan | 10.24432/C5D010 |
| pendigits | Pen-Based Recognition of Handwritten Digits | E. Alpaydin, F. Alimoglu | 10.24432/C5MG6K |
| shuttle | Statlog (Shuttle) | none given | 10.24432/C5WS31 |
| sonar | Connectionist Bench (Sonar, Mines vs. Rocks) | T. Sejnowski, R. Gorman | 10.24432/C5T01Q |
| spambase | Spambase | M. Hopkins, E. Reeber, G. Forman, J. Suermondt | 10.24432/C53G6X |
| spectf | SPECTF Heart | K. Cios, L. Kurgan, L. Goodenday | 10.24432/C5N015 |
| vehicle | Statlog (Vehicle Silhouettes) | P. Mowforth, B. Shepherd | 10.24432/C5HG6N |
| waveform-21 | Waveform Database Generator (Version 1) | L. Breiman, C. J. Stone | 10.24432/C5CS3C |
| waveform-40 | Waveform Database Generator (Version 2) | L. Breiman, C. J. Stone | 10.24432/C56014 |
| wdbc | Breast Cancer Wisconsin (Diagnostic) | W. Wolberg, O. Mangasarian, W. N. Street | 10.24432/C5DW2B |
| wine-quality-red, wine-quality-white | Wine Quality | P. Cortez, A. Cerdeira, F. Almeida, T. Matos, J. Reis | 10.24432/C56S3T |
| wine-recognition | Wine | S. Aeberhard, M. Forina | 10.24432/C5PC7J |
| wpbc | Breast Cancer Wisconsin (Prognostic) | W. Wolberg, W. N. Street, O. Mangasarian | 10.24432/C5GK50 |

## From the Penn Machine Learning Benchmarks

The other seven, appendicitis, lupus, phoneme, pima, ring, texture and twonorm, are those of PMLB
(https://github.com/EpistasisLab/pmlb), row by row; PMLB had pima until February 2025. That repository is under the
MIT licence, and says nothing on the terms of each dataset: we found no stated licence of their own. For lupus it
gives the source, https://www.openml.org/d/472, from M. Abrahamowicz, T. MacKenzie, J. M. Esdaile, *J Am Stat
Assoc* 1996; 91:1432–9.

## In published experiments with tree ensembles

Each of the 33 datasets is in the experiments of a published paper that uses tree ensembles. We name one paper
for each dataset; there are others.

- Y. Izza, J. Marques-Silva, *On Explaining Random Forests with SAT*, IJCAI 2021: appendicitis, banknote, glass2,
  iris, karhunen, letter, magic, new-thyroid, pendigits, phoneme, ring, shuttle, sonar, spambase, spectf, texture,
  twonorm, waveform-21, waveform-40, wdbc, wine-recognition, wpbc.
- Y. Izza, A. Ignatiev, S. Rubin, J. Marques-Silva, P. J. Stuckey, *Most General Explanations of Tree Ensembles*,
  IJCAI 2025, 5463–5471, https://doi.org/10.24963/ijcai.2025/608: bupa, haberman, lupus.
- L. Breiman, *Random Forests*, Machine Learning 45, 2001, 5–32, https://doi.org/10.1023/A:1010933404324: glass,
  pima (there "diabetes"), vehicle.
- The paper of PMLB, cited below, which compares thirteen methods on every dataset of the collection, random forests
  and gradient tree boosting among them: factors, fourier, zernike, wine-quality-red, wine-quality-white.

## Thanks, and how to cite the sources

We thank those who gave these datasets, the curators of the two collections, and the authors of RFxpl.

- UCI: M. Kelly, R. Longjohn, K. Nottingham, *The UCI Machine Learning Repository*, https://archive.ics.uci.edu.
- PMLB: R. S. Olson, W. La Cava, P. Orzechowski, R. J. Urbanowicz, J. H. Moore, *PMLB: a large benchmark suite for
  machine learning evaluation and comparison*, BioData Mining 10:36, 2017,
  https://doi.org/10.1186/s13040-017-0154-4.
- RFxpl: Y. Izza, J. Marques-Silva, *On Explaining Random Forests with SAT*, IJCAI 2021, 2584–2591,
  https://doi.org/10.24963/ijcai.2021/356.
