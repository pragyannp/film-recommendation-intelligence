# Film recommendation intelligence

**Which ten films should each person see?**

A film service owns 17,770 films, and a member sees only ten of them at a time. If the ten are right, the member finds something to love and comes back. If they are the same ten for everybody, most of the catalogue has been paid for and is never seen, since 3.5% of the films carry half of all ratings.

The idea behind this project is that a member's past can be translated into a position among tastes. An **encoder-decoder** learns this position from 100 million ratings of the Netflix Prize and foretells the films a member will love in the next two months, and a **clustering** that is learnt together with it divides the members into eight segments. **ALS matrix factorisation**, **association rules** and the **communities** of the film network add what the encoder-decoder doesn't know, and a choice model decides how much each of them counts.

![The positions of 20,000 members, coloured by their segment](reports/figures/04_positions.png)

## What the encoder-decoder adds

A model with many parts always looks impressive, and so its centre has to show what it adds. All models were built on ratings before 1 September 2005 and judged on what 60,000 members loved in September and October, with the whole catalogue in competition.

| The list comes from | Members who find a film they love | Loved films per 1,000 places | Different films shown |
|---|---|---|---|
| The most loved films of the month | 36.0% | 61 | 175 |
| The highest stars, by ALS alone (the first version) | 10.2% | 14 | 5,251 |
| One list for each segment | 41.1% | 78 | 446 |
| ALS, association rules and communities together | 44.7% | 97 | 1,626 |
| **The encoder-decoder alone** | **50.2%** | **109** | 3,818 |
| **All methods together** | **50.6%** | **112** | 2,838 |

With the encoder-decoder, **5.9 members in 100 more** find a film they love than with all the other methods together (95% interval 5.6 to 6.2), and the same ten places hold 16% more loved films.

![What the encoder-decoder adds](reports/figures/08_what_the_encoder_decoder_adds.png)

## The model in equations

**The encoder.** It sums up what member $u$ loved and what they only rated, over all years and over the last three months (the four groups $P_{ut}$), and returns a bell curve around their position $z$.

```math
q_\phi(z\mid h_u)=\mathcal N\big(\mu_\phi(h_u),\,\operatorname{diag}\sigma_\phi^2(h_u)\big),\qquad
h_u=\sum_t\frac{1}{\sqrt{n_{ut}+1}}\sum_{i\in P_{ut}}e_{ti}
```

**The decoder.** From the position it gives the chance that film $i$ is the next one the member loves, among all films they haven't rated yet ($R_u$ are the rated ones). It is a multinomial logit, the model economists use for a choice among many alternatives, whose tastes $w_i$ are learnt instead of assumed. $x_i$ says how much the film is loved these days.

```math
p_\theta(i\mid z)=\frac{\exp V_i(z)}{\sum_{j\notin R_u}\exp V_j(z)},\qquad V_i(z)=w_i^\top z+b_i+(a+Az)^\top x_i
```

**The clustering.** The positions don't lie under one bell curve but under a mixture of eight, and every one of them is a segment. A member belongs to segment $k$ with the share $\gamma_{uk}$.

```math
p(z)=\sum_{k=1}^{8}\pi_k\,\mathcal N(z;\mu_k,\sigma^2),\qquad
\gamma_{uk}=\frac{\pi_k\,\mathcal N(z_u;\mu_k,\sigma^2)}{\sum_j\pi_j\,\mathcal N(z_u;\mu_j,\sigma^2)}
```

**One loss for both.** The first part asks for the films $F_u$ that were loved in the following two months, the second draws the positions towards the segments. A segment is therefore a group of members who will reach for similar films next.

```math
\mathcal L=\sum_u\Big(-\frac{1}{\sqrt{|F_u|}}\sum_{i\in F_u}\log p_\theta(i\mid z_u)+\beta\,\mathrm{KL}\big(q_\phi(z\mid h_u)\,\|\,p(z)\big)\Big)
```

**ALS.** Members and films form a network with two kinds of nodes, in which a rating is a link and 98.8% of the links are missing. ALS estimates how many stars they would carry. With one side fixed, the other is a ridge regression, so that the two sides are solved in turns.

```math
\hat r_{ui}=\mu+b_u+b_i+p_u^\top q_i,\qquad
\begin{pmatrix}p_u\\ b_u\end{pmatrix}=\Big(\sum_{i\in R_u}\tilde q_i\tilde q_i^\top+\lambda n_uI\Big)^{-1}\sum_{i\in R_u}(r_{ui}-\mu-b_i)\,\tilde q_i,\qquad
\tilde q_i=\begin{pmatrix}q_i\\ 1\end{pmatrix}
```

The two models answer different questions. The decoder says whether a member would **reach for** a film, and ALS how they would **rate** it. A second ALS runs over all films and only asks which of them were loved ($L_u$). Its film vectors are the first guess of the encoder-decoder, which helps 56.3% of the members when it begins with them and 52.0% when it begins with random numbers (July and August).

```math
\min\sum_u\Big(\sum_{i\in L_u}w_{ui}(1-p_u^\top q_i)^2+w_0\sum_i(p_u^\top q_i)^2\Big)+\lambda\Big(\sum_un_u\lVert p_u\rVert^2+\sum_in_i\lVert q_i\rVert^2\Big)
```

## The eight segments

| Segment | Members | Ratings a month | Films it loves far more than others do |
|---|---|---|---|
| New releases | 21% | 13.5 | Are We There Yet?, Miss Congeniality 2: Armed and Fabulous, A Cinderella Story, White Chicks |
| Thrillers of the nineties | 14% | 2.5 | Along Came a Spider, Double Jeopardy, Lethal Weapon 4, The General's Daughter |
| Action and science fiction | 13% | 20.3 | Predator, Blade, Pitch Black, The Matrix: Revolutions |
| World and independent cinema | 13% | 7.4 | Maria Full of Grace, The Motorcycle Diaries, Kinsey, The Station Agent |
| Musicals and feel-good films | 13% | 16.6 | My Fair Lady, While You Were Sleeping, The Sound of Music, The American President |
| Auteur cinema | 11% | 17.5 | Rushmore, Dr. Strangelove, This Is Spinal Tap, A Clockwork Orange |
| Modern cult films | 9% | 9.2 | Swingers, Snatch, The Royal Tenenbaums, Lock, Stock and Two Smoking Barrels |
| Old Hollywood | 8% | 10.3 | The Bridge on the River Kwai, North by Northwest, Chinatown, Rear Window |

The names are mine and follow from the films. As campaigns, with one list of ten films for a whole segment, the eight earn 13% more loved films than one list for everybody (July and August 2005). Groups of equally busy members, which K-Means found in the first version of this project, earn nothing more. The borders themselves are a convention, though. K-Means on the positions of the joint model draws them a little better (98 loved films per 1,000 places against 93), and no method finds quite the same groups again in another half of the members.

## Results

Unless a row says otherwise, the results come from two months that took no part in choosing the model.

| Decision | Result | Where |
|---|---|---|
| A list for every member instead of one for all | 50.6% of the members find a film they love, against 36.0% | notebook 4 |
| What the encoder-decoder adds to all other methods | 5.9 points (5.6 to 6.2) | notebook 3 |
| Weights of the six opinions | decoder 1.16, loved lately 0.25, ALS 0.21, community 0.15, segment −0.01, rules −0.04 | notebook 3 |
| The film vectors of ALS as the first guess of the encoder-decoder | 56.3% of the members helped, against 52.0% (July and August) | notebook 4 |
| No film on more than 5% of the lists | The busiest film falls from 47% to 5%, and the lists still help 46.4% | notebook 5 |
| Who goes quiet | The segment adds almost nothing to a member's activity (area under the curve 0.830 against 0.826) | notebook 3 |
| Forty questions to a new member | 73 loved films per 1,000 places instead of 63, yet no more members helped than with the popular list (37% and 38%) | notebook 4 |
| Two months without a new training | The advantage over the popular list falls from +13.2 to −1.1 points, and with a new training it is +10.3 | notebook 5 |

## Supporting methods

**Association rules with a fair lift.** The usual lift compares a pair of films with a world in which all members are alike. A member who loves a thousand films puts half a million pairs into the count, and so nearly every pair seems connected: the median lift is 3.8. The fair lift compares the pair with a world in which every member loves as many films, and every film has as many admirers, as in the data. Its median is 1.09.

```math
\text{lift}=\frac{\Pr(A\cap B)}{\Pr(A)\Pr(B)},\qquad
\text{fair lift}=\frac{n_{AB}}{\sum_up_{uA}\,p_{uB}},\qquad
p_{ui}=\frac{x_uy_i}{1+x_uy_i}\ \text{ with }\ \sum_ip_{ui}=d_u,\ \sum_up_{ui}=d_i
```

**Community detection.** Every film keeps its ten strongest partners with a fair lift of at least 1.5. Louvain then finds 26 communities with a modularity of 0.78, against 0.02 in the first version of this project, in which every film was linked to every other. PageRank finds the hubs and betweenness the films between two tastes.

```math
Q=\frac{1}{2m}\sum_{ij}\Big(w_{ij}-\frac{k_ik_j}{2m}\Big)\mathbb 1[c_i=c_j],\qquad
PR(i)=\frac{1-d}{n}+d\sum_j\frac{w_{ji}}{\sum_kw_{jk}}PR(j)
```

![The network of the 900 most loved films and its communities](reports/figures/07_network.png)

**The choice model.** A conditional logit (McFadden) weighs the six opinions about a member and a film, and was estimated on July and August.

```math
V_{ui}=\beta_1\log p_\theta(i\mid z_u)+\beta_2\hat r_{ui}+\beta_3\,\text{rules}_{ui}+\beta_4\,\text{community}_{ui}+\beta_5\,\text{segment}_{ui}+\beta_6\,\text{lately}_i
```

**The price of a place.** A film may stand on at most a share $c$ of the lists, so that the catalogue is used and no film runs out. The dual problem gives every film a price $q_i$, and a member simply sees the ten films with the highest $p_{ui}-q_i$.

```math
\max_x\sum_{u,i}p_{ui}x_{ui}\quad\text{subject to}\quad\sum_ix_{ui}=10,\ \ \sum_ux_{ui}\le cU,\qquad
q_i\Big(\sum_ux_{ui}-cU\Big)=0
```

## The project in five notebooks

They are saved with their output and can be read here without running anything. Every equation stands where it is used.

| Stage | The question | What it contains |
|---|---|---|
| [1 Frame the decision](notebooks/1_frame_the_decision.ipynb) | Who decides, and what must never happen? | The long tail, the exam, and the simple rule to beat |
| [2 Write the structure](notebooks/2_write_the_structure.ipynb) | What behaviour produced this data? | The encoder-decoder and its segments, ALS, association rules, the network of films |
| [3 Identify the effect](notebooks/3_identify_the_effect.ipynb) | What can this data really tell us? | What the encoder-decoder adds, the weight of every method, the ways to segment, who goes quiet |
| [4 Fit the data, then run it forward](notebooks/4_fit_and_run_forward.ipynb) | How big is it, and what happens next? | The unseen months, calibration, an invented visitor, members without a history |
| [5 Decide, sign and keep watching](notebooks/5_decide_and_watch.ipynb) | What should we do, and when should we stop trusting this? | The price of a place, campaigns for the segments, an alarm and a [memo](reports/memo.md) |

## How it is built

```mermaid
flowchart LR
  A[Text files<br>100 million ratings] -->|C++| B[Compact store]
  A -->|SQL, DuckDB| C[Warehouse<br>7 checks]
  B -->|C++| D[ALS<br>stars and choices]
  B -->|C++| E[Pairs of films<br>fair lift]
  E --> F[Louvain, PageRank<br>film network]
  D -->|first guess| G[Encoder-decoder<br>PyTorch]
  G <-->|one loss| H[Eight segments]
  G --> I[Conditional logit<br>six opinions]
  H --> I
  D --> I
  E --> I
  F --> I
  I --> J[Prices<br>ten films each]
  H --> K[Campaigns]
  J --> L[FastAPI]
  J --> M[Monthly alarm]
```

| Where | What |
|---|---|
| `cpp/` | Reading the text files, ALS and the counting of all pairs, on every core of the computer |
| `sql/` | Checks, the catalogue, the members and the months |
| `src/film_intelligence/` | `encoder_decoder`, `segments`, `als`, `rules`, `network`, `choice`, `price`, `onboarding`, `exam`, `monitor`, `api` |
| `tests/` | 33 tests on an invented catalogue whose tastes are known, so that no download is needed |

The training, the exam and the prices were run a second time from the text files. The share of members helped came out the same to within 0.01 points for every list.

## Run it

Python 3.11 or newer, and a C++ compiler (g++ or clang).

```bash
pip install -r requirements.txt && pip install --no-deps -e .
pip install pytest httpx && pytest               # works without the data

# with the files of the Netflix Prize in data/raw, see data/README.md
python -m film_intelligence all                  # a little over two hours on a laptop with 14 GB of memory
python -m film_intelligence serve                # http://127.0.0.1:8000/docs
```

Ask it for the next films of somebody who loves *Amelie*, *Lost in Translation* and *The Royal Tenenbaums*. `GET /films?search=amelie` gives the numbers of the films:

```bash
curl -X POST http://127.0.0.1:8000/recommend -H "Content-Type: application/json" \
  -d '{"loved": [6029, 12232, 8782], "count": 3}'
```

```json
{"segment": 5, "share": 0.99, "films": [
  {"film": 2122, "title": "Being John Malkovich", "year": 1999, "chance": 0.084,
   "adds": {"decoder": 6.24, "stars": 0.29, "rules": -0.01, "community": 0.11, "segment": -0.03, "lately": 0.81},
   "because_of": {"film": 12232, "title": "Lost in Translation", "year": 2003, "adds": 0.32}},
  {"film": 5226, "title": "Rushmore", "year": 1998, "chance": 0.084,
   "adds": {"decoder": 6.14, "stars": 0.33, "rules": -0.02, "community": 0.23, "segment": -0.03, "lately": 0.76},
   "because_of": {"film": 8782, "title": "The Royal Tenenbaums", "year": 2001, "adds": 0.82}},
  {"film": 571, "title": "American Beauty", "year": 1999, "chance": 0.081,
   "adds": {"decoder": 6.04, "stars": 0.37, "rules": 0.0, "community": 0.11, "segment": -0.03, "lately": 0.87},
   "because_of": {"film": 12232, "title": "Lost in Translation", "year": 2003, "adds": 0.24}}
]}
```

`adds` says how much each opinion lifts the film above an ordinary one, and `because_of` is the loved film without which the recommendation would lose the most. `GET /rules?film=6029` gives the films loved by the same members. There is a `Dockerfile` too, with the commands at its top.

## What is still concealed

- **What a recommendation causes.** Nobody recorded what the members were shown. A film that was on the list and was loved afterwards might have been found without it, and only an experiment would tell the two apart.
- **What was watched and never rated.** The files hold ratings, and a member who watched a film without rating it looks like one who never saw it.
- **Whether the segments are real groups.** HDBSCAN, which looks for dense groups, finds none. Taste is a continuum, and the eight segments are useful districts of it with borders that somebody had to draw.
- **How it does today.** The ratings end in 2005, when films came by post. The method carries over, whereas the numbers don't.

## Credits

The data is that of the Netflix Prize, which Netflix made available for research. This project isn't connected with Netflix or endorsed by it, uses the data for study only, and contains no ratings and nothing about a single member. J. Bennett and S. Lanning, *The Netflix Prize*, KDD Cup and Workshop (2007). Typeface: Archivo, SIL Open Font License. Edits assisted by AI.

**References.** Zhou and others, *Large-scale parallel collaborative filtering for the Netflix Prize* (2008). Hu, Koren and Volinsky, *Collaborative filtering for implicit feedback datasets* (2008). Kingma and Welling, *Auto-encoding variational Bayes* (2014). Liang and others, *Variational autoencoders for collaborative filtering* (2018). Jiang and others, *Variational deep embedding: an unsupervised and generative approach to clustering* (2017). McFadden, *Conditional logit analysis of qualitative choice behavior* (1974). Agrawal, Imieliński and Swami, *Mining association rules between sets of items in large databases* (1993). Saracco and others, *Inferring monopartite projections of bipartite networks* (2017). Blondel and others, *Fast unfolding of communities in large networks* (2008). Page and others, *The PageRank citation ranking* (1999). Benjamini and Hochberg, *Controlling the false discovery rate* (1995).
