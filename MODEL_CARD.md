# Model card

**What it does.** For a member with some ratings it gives the ten films they are most likely to love (four or five stars) within the next two months, the chance of each, and the segment they belong to. It uses only what was known before the day it is asked.

**What it is.** An encoder-decoder with a clustering inside it. The encoder turns the rated films into a position of 64 numbers, a mixture of eight normal distributions says to which segments this position belongs, and the decoder, a multinomial logit, gives every unseen film its chance. ALS matrix factorisation, association rules, the communities of the film network and what is loved lately join it in a conditional logit, which weighs all opinions. All settings are in `src/film_intelligence/settings.py`.

**What it learnt from.** The ratings of the Netflix Prize before 1 September 2005. The weights, the strength of the clustering and the number of segments were chosen on July and August 2005.

**How well it does**, on 60,000 members in September and October 2005:

| The list comes from | Members who find a film they love | Loved films per 1,000 places | Different films shown |
|---|---|---|---|
| The most loved films of the month | 36.0% | 61 | 175 |
| The highest stars, by ALS alone (the first version) | 10.2% | 14 | 5,251 |
| One list for each segment | 41.1% | 78 | 446 |
| ALS, association rules and communities together | 44.7% | 97 | 1,626 |
| **The encoder-decoder alone** | **50.2%** | **109** | 3,818 |
| **All methods together** | **50.6%** | **112** | 2,838 |

- **The encoder-decoder** adds 5.9 points to all the other methods (95% interval 5.6 to 6.2). ALS gives it its first guess, without which it helps 4.3 points fewer members on July and August.
- **The rules and the segment** add nothing to the list of a single member once the decoder is known (weights −0.04 and −0.01). They serve the network and the campaigns.
- **The chances** are a little too high at the top. The tenth of the recommendations with the highest chances promises 16% and keeps 14%, the lowest promises 3% and keeps 3%.
- **Members with a short history** gain as well. With 5 to 20 ratings, 43% find a film they love, against 35% with the popular list.
- **New members** should begin with the popular list. Answers to a few questions help no more of them (37% with forty questions about the most loved films, 38% without any), and the whole model with its usual weights does worse on so little (30%). The answers of the web service for somebody who names three films show their taste and aren't a tested forecast. This test was run twice on the exam months, as notebook 4 explains.
- **It ages quickly.** Its advantage over the popular list is +13.2 points in the first month, +6.2 in the second and −1.1 in the third. After a new training on 1 November it is +10.3 in November and +8.5 in December. The model should therefore learn every month.

**The segments.** They are described by films and never by who the members are. The names are mine and follow from the films. As campaigns, with one list of ten films for a whole segment, the eight earn 13% more loved films than one list for everybody (July and August 2005). Groups of equally busy members, which K-Means found in the first version of this project, earn nothing more. The borders themselves are a convention, though. K-Means on the positions of the joint model draws them a little better (98 loved films per 1,000 places against 93), and no method finds quite the same groups again in another half of the members.

**Don't use it for**

- single members in any other way than recommending films. Taste can reveal belief, orientation or health, and Narayanan and Shmatikov showed in 2008 that members of this data set could be recognised with a little outside knowledge. Nothing here is published about a single member, and nothing should be.
- foretelling who will leave. The segments hardly help with it (notebook 3).
- films that nobody has rated yet. The model has no other knowledge about a film than its ratings.
- a claim that a recommendation *caused* a film to be loved. The data doesn't say what members were shown.

**When to stop trusting it.** The share of members helped, minus that of the popularity list, is measured every month. When even the upper end of its 95% interval falls below half of the advantage of its first month, the model has to learn again. Until then the list of the most loved films is the safe choice. Notebook 5 shows it.

**Before a release** every version has to pass the evals in `src/film_intelligence/evals.py`. This one passes the six that decide about a release and fails the one about new members, who therefore keep the popular list. The limits were set when the results were known, and so they are a real exam only for the next version.

**Before real use** it would need newer data, the number of copies or the cost of every film for the limit on places, and an A/B test in which half of the members keep the popular list. The test is planned and hasn't been run. To notice 2% more loved films it takes 108,000 members in each group and eight weeks, and its result is read once, at the end.
