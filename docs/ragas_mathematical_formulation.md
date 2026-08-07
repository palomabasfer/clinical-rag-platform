# Mathematical Formulation: RAGAS & RRF Fusion

Reciprocal Rank Fusion (RRF) score for document $d$:

$$RRF(d) = \sum_{m \in M} \frac{w_m}{k + r_m(d)}$$

where $r_m(d)$ is the rank of document $d$ in retriever $m$, $k = 60$, and $w_m$ is the retriever weight.
