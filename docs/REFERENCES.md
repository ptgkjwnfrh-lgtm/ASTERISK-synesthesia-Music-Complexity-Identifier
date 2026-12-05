# References

Works the specification relies on (spec §22) and works used to fill gaps in
the build (see `docs/DECISIONS.md`). Each entry names where in the code it is
used.

## From the specification

### Musical complexity and MIR
- Aljanaki, A. & Soleymani, M. (2018). Mid-level perceptual musical feature modeling. *ISMIR*. https://archives.ismir.net/ismir2018/paper/000183.pdf — construct framing for perceptual mid-level descriptors.
- Nieto, O., Mysore, G. J., Wang, C., Smith, J. B. L., Schlüter, J., Grill, T. & McFee, B. (2020). Audio-based music structure analysis: current trends, open challenges, and applications. *TISMIR* 3(1). https://transactions.ismir.net/articles/54 — `features/form.py` (3 s boundary tolerance; structure models as challengers).
- Odekerken, D., Koops, H. V. & Volk, A. (2021). Improving audio chord estimation (title as cited in the specification). *TISMIR*. — chord-estimation limits informing `features/harmony.py` support rules.
- Holzapfel, A., Krebs, F. & Srinivasamurthy, A. (2014). Tracking the "odd": meter inference in a culturally diverse music corpus. *ISMIR*. — why pulse/meter evidence must be able to abstain.
- Holzapfel, A., Sturm, B. L. & Coeckelbergh, M. (2018). Ethical dimensions of music information retrieval technology. *TISMIR* 1(1). — product-use boundaries.
- Morgan et al. (2020). Melody prediction through familiarity and expertise. *Frontiers in Psychology*. https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2020.557398/full — familiarity as a covariate (spec §5.2, §6.2).
- Milne, A. J. (2026). Music Perception Toolbox. *TISMIR*. — cited by the specification; not yet integrated.

### Statistical methods
- *A diagnostic framework for the Bradley–Terry model.* Journal of the Royal Statistical Society Series A. https://rss.onlinelibrary.wiley.com/doi/full/10.1111/rssa.12959 — `comparisons/davidson.py::posterior_predictive_check`. The specification attributes this paper to "Turner et al."; the author list should be checked against the publisher page before citing it externally.
- Davidson, R. R. (1970). On extending the Bradley–Terry model to accommodate ties in paired comparison experiments. *JASA* 65(329), 317–328. — `comparisons/davidson.py`.
- Oliveira, R. I., Orenstein, P., Ramos, T. & Romano, J. V. (2024). Split conformal prediction and non-exchangeable data. *JMLR* 25. https://jmlr.org/papers/v25/23-1553.html — `scoring/conformal.py`.
- Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science* 8(4). https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/ — `evaluation/hypothesis.py`.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70. — `evaluation/hypothesis.py::holm`.

### Sensory and synesthesia research
- Palmer, S. E., Schloss, K. B., Xu, Z. & Prado-León, L. R. (2013). Music–color associations are mediated by emotion. *PNAS* 110(22), 8836–8841. https://doi.org/10.1073/pnas.1212562110 — `language/lexicon.py`.
- Ward, J. et al. (2024). Synaesthesia, music preference, and sound–color associations. *Psychology of Music*. — `language/lexicon.py`, spec §15.
- Shen et al. (2024). Color and tone color: crossmodal correspondences with musical instrument timbre. *Frontiers in Psychology*. — `language/lexicon.py`.

## Added during the build

### Comparison design and estimation
- Davidson, R. R. & Beaver, R. J. (1977). On extending the Bradley–Terry model to incorporate within-pair order effects. *Biometrics* 33(4), 693–702. — D-03.
- Shah, N. B., Balakrishnan, S., Bradley, J., Parekh, A., Ramchandran, K. & Wainwright, M. J. (2016). Estimation from pairwise comparisons: sharp minimax bounds with topology dependence. *JMLR* 17. — `comparisons/graph.py`.
- Hendrickx, J. M., Olshevsky, A. & Saligrama, V. (2019). Graph resistance and learning from pairwise comparisons. *ICML*. — `comparisons/graph.py` (effective resistance).
- Rubin, D. B. (1987). *Multiple Imputation for Nonresponse in Surveys.* Wiley. — D-09.
- Carpenter, J. R. & Kenward, M. G. (2013). *Multiple Imputation and its Application.* Wiley. — D-09 (δ-adjustment).
- Little, R. J. A. & Rubin, D. B. (2019). *Statistical Analysis with Missing Data*, 3rd ed. Wiley. — D-09.

### Prediction, calibration and inference
- Vovk, V., Gammerman, A. & Shafer, G. (2005). *Algorithmic Learning in a Random World.* Springer. — Mondrian conformal, `scoring/conformal.py`.
- Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J. & Wasserman, L. (2018). Distribution-free predictive inference for regression. *JASA* 113(523). — `scoring/conformal.py`.
- Dunn, R., Wasserman, L. & Ramdas, A. (2023). Distribution-free prediction sets for two-layer hierarchical models. *JASA*. — D-08.
- Eilers, P. H. C. & Marx, B. D. (1996). Flexible smoothing with B-splines and penalties. *Statistical Science* 11(2), 89–121. — D-10.
- Ledoit, O. & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *J. Multivariate Analysis* 88(2), 365–411. — D-12.
- Kish, L. (1965). *Survey Sampling.* Wiley. — effective sample size, `scoring/reference.py`.
- Potter, F. J. (1990). A study of procedures to identify and trim extreme sampling weights. *Proc. ASA Survey Research Methods Section.* — D-16.
- Field, C. A. & Welsh, A. H. (2007). Bootstrapping clustered data. *JRSS-B* 69(3), 369–390. — `evaluation/metrics.py`.
- Cameron, A. C., Gelbach, J. B. & Miller, D. L. (2008). Bootstrap-based improvements for inference with clustered errors. *Review of Economics and Statistics* 90(3), 414–427. — `evaluation/metrics.py`.
- Schuirmann, D. J. (1987). A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. *J. Pharmacokinetics and Biopharmaceutics* 15(6), 657–680. — `evaluation/hypothesis.py`.
- Künsch, H. R. (1989). The jackknife and the bootstrap for general stationary observations. *Annals of Statistics* 17(3). — feature uncertainty (`features/context.py::block_bootstrap_se`).

### Signal analysis
- Mauch, M. & Dixon, S. (2014). pYIN: a fundamental frequency estimator using probabilistic threshold distributions. *ICASSP*. — `features/melody.py`.
- Longuet-Higgins, H. C. & Lee, C. S. (1984). The rhythmic interpretation of monophonic music. *Music Perception* 1(4), 424–441. — `features/rhythm.py`, D-05.
- Gómez, F., Melvin, A., Rappaport, D. & Toussaint, G. T. (2005). Mathematical measures of syncopation. *Bridges*. — D-05.
- Fitch, W. T. & Rosenfeld, A. J. (2007). Perception and production of syncopated rhythms. *Music Perception* 25(1), 43–58. — D-05.
- Pearce, M. T. (2005). *The Construction and Evaluation of Statistical Models of Melodic Structure in Music Perception and Composition.* PhD thesis, City University London. — IDyOM viewpoints, `features/sequence.py`.
- Pearce, M. T. (2018). Statistical learning and probabilistic prediction in music cognition. *Annals of the New York Academy of Sciences* 1423(1). — `features/sequence.py`.
- Cleary, J. G. & Witten, I. H. (1984). Data compression using adaptive coding and partial string matching. *IEEE Trans. Communications* 32(4). Moffat, A. (1990). Implementing the PPM data compression scheme. *IEEE Trans. Communications* 38(11). — PPM escape method, `features/sequence.py`.
- Krumhansl, C. L. & Kessler, E. J. (1982). Tracing the dynamic changes in perceived tonal organization. *Psychological Review* 89(4); Krumhansl, C. L. (1990). *Cognitive Foundations of Musical Pitch.* OUP. — key profiles, `features/harmony.py`.
- Harte, C., Sandler, M. & Gasser, M. (2006). Detecting harmonic change in musical audio. *Proc. ACM Workshop on Audio and Music Computing Multimedia.* — HCDF, `features/harmony.py`.
- Tymoczko, D. (2006). The geometry of musical chords. *Science* 313(5783). — voice-leading distance, `features/harmony.py`.
- Plomp, R. & Levelt, W. J. M. (1965). Tonal consonance and critical bandwidth. *JASA* 38(4); Sethares, W. A. (1993). Local consonance and the relationship between timbre and scale. *JASA* 94(3). — roughness, `features/harmony.py`.
- Foote, J. (2000). Automatic audio segmentation using a measure of audio novelty. *ICME*. — `features/sequence.py::foote_novelty`.
- Lee, D. D. & Seung, H. S. (1999). Learning the parts of objects by non-negative matrix factorization. *Nature* 401; Smaragdis, P. & Brown, J. C. (2003). Non-negative matrix factorization for polyphonic music transcription. *WASPAA*. — `features/texture.py`.
- Logan, B. (2000). Mel frequency cepstral coefficients for music modeling. *ISMIR*; Aucouturier, J.-J. & Pachet, F. (2004). Improving timbre similarity: how high is the sky? *J. Negative Results in Speech and Audio Sciences* 1(1). — `features/timbre.py`.
- Elliott, T. M., Hamilton, L. S. & Theunissen, F. E. (2013). Acoustic structure of the five perceptual dimensions of timbre in orchestral instrument tones. *JASA* 133(1). — `features/timbre.py` modulation feature.
- ITU-R BS.1770-4 (2015). Algorithms to measure audio programme loudness and true-peak audio level; EBU Tech 3341 (loudness metering) and EBU Tech 3342 (loudness range). — `features/dynamics.py`.
- Scheirer, E. & Slaney, M. (1997). Construction and evaluation of a robust multifeature speech/music discriminator. *ICASSP*. — D-13.
- Haitsma, J. & Kalker, T. (2002). A highly robust audio fingerprinting system. *ISMIR*. — D-14.

### Software
- McFee, B. et al. librosa (ISC licence). https://librosa.org
- Steinmetz, C. J. & Reiss, J. D. pyloudnorm (MIT licence). https://github.com/csteinmetz1/pyloudnorm
- scikit-learn (BSD-3), SciPy (BSD-3), NumPy (BSD-3), python-soundfile (BSD-3) / libsndfile (LGPL-2.1).
