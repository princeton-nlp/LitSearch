# LitSearch Data License

The LitSearch dataset, hosted on HuggingFace at [`princeton-nlp/LitSearch`](https://huggingface.co/datasets/princeton-nlp/LitSearch), is made available under the [Open Data Commons Attribution License (ODC-By) v1.0](https://opendatacommons.org/licenses/by/1-0/).

Copyright (c) 2024 Princeton Natural Language Processing

This covers the `query`, `corpus_clean` and `corpus_s2orc` configurations, including the LitSearch queries, gold paper annotations, specificity and quality annotations, and the selection and arrangement of the retrieval corpus.

## Third-party content

The retrieval corpus is derived from the [Semantic Scholar Open Research Corpus (S2ORC)](https://github.com/allenai/s2orc), which is released by the Allen Institute for AI under ODC-By v1.0. The titles, abstracts, full text and other metadata of the individual papers in the corpus remain subject to the licenses and terms of their original sources. Users are responsible for complying with those terms.

## Attribution

If you use or redistribute LitSearch, please attribute it by citing:

```bibtex
@inproceedings{ajith2024litsearch,
   title={LitSearch: A Retrieval Benchmark for Scientific Literature Search},
   author={Ajith, Anirudh and Xia, Mengzhou and Chevalier, Alexis and Goyal, Tanya and Chen, Danqi and Gao, Tianyu},
   booktitle={Empirical Methods in Natural Language Processing (EMNLP)},
   year={2024}
}
```

Please also follow the attribution requirements for S2ORC described in its own license.
