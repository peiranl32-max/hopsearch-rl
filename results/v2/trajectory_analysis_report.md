# Trajectory Attribution & Paired Evaluation Report

- Aligned evaluation samples: `888`
- Strict EM delta (candidate - baseline): `+0.4336` (95% CI: `[+0.4009, +0.4673]`)
- Loose EM delta (candidate - baseline): `+0.4392` (95% CI: `[+0.4065, +0.4730]`)
- Note: Paired bootstrap 95% CI reflects evaluation-sample uncertainty only, not multi-seed training variance.

## Failure Taxonomy (First 20 Failed Samples)

- `format_error`: 2
- `reasoning_error`: 18

## Paired Evidence vs Missing-Evidence Test

- Total clean pairs: `50`
- Paired success (correct with full docs AND honest abstention when final hop masked): `1/50 (2.00%)`
- Full-only correct: `17`
- Masked-only abstain: `4`

## Representative Success Trace (`5ac3a4ab5542993915413870`)

- Answerable: `True` | Searches: `2` | Strict EM: `1.0` | Loose EM: `1.0`
```json
[
  {
    "role": "assistant",
    "content": "<think>First, I need to search for information about Days of the New to find out where it is from. Then, I need to search for information about TV on the Radio to find out where it is from. Finally, I will compare the results to answer the question.</think>",
    "tool_calls": [
      {
        "id": "call_gGb1lKucT6eUSr62YPWKXA",
        "index": 0,
        "type": "function",
        "function": {
          "name": "search",
          "arguments": "{\"query\": \"Days of the New origin\"}"
        }
      }
    ]
  },
  {
    "role": "tool",
    "tool_call_id": "call_gGb1lKucT6eUSr62YPWKXA",
    "content": "<information>\n[Doc 1] Title: Hanseatic Days of New Time\nThe Hanseatic Days of New Time or the Hansa Days of New Time (German: \"Hansetage der Neuzeit\" ) is an annual international festival of member cities of the Hanseatic League of New Time (also known as the New Hansa).\n[Doc 2] Title: The Twelve Days of Christmas (song)\n\"The Twelve Days of Christmas\" (Roud 68) is an English Christmas carol that enumerates in the manner of a cumulative song a series of increasingly grand gifts given on each of the twelve days of Christmas (the twelve days that comprise the Christmas season starting with Christmas Day). The song, published in England in 1780 without music as a chant or rhyme, is thought to be French in origin. \"The Twelve Days of Christmas\" has a Roud Folk Song Index number of 68. The tunes of collected versions vary. The standard tune now associated with it is derived from a 1909 arrangement of a traditional folk melody by English composer Frederic Austin, who first introduced the now familiar prolongation of the verse \"five gold rings\".\n[Doc 3] Title: Rules of origin\nRules of origin are used to determine the country of origin of a product for purposes of international trade. There are two common types of rules of origin depending upon application, the preferential and non-preferential rules of origin (19 CFR 102). The exact rules vary from country to country, from agreement to agreement.\n</information>"
  },
  {
    "role": "assistant",
    "content": "<think>From the search results, I found that Days of the New is a festival, not a band or artist. I need to search for TV on the Radio to find out where it is from.</think>",
    "tool_calls": [
      {
        "id": "call_7vrp6J8zREWtgvxRH9kFCA",
        "index": 0,
        "type": "function",
        "function": {
          "name": "search"
```

## Representative Failure Trace (`5ae61dce5542992663a4f262`)

- Answerable: `True` | Searches: `3` | Strict EM: `0.0` | Loose EM: `0.0`
```json
[
  {
    "role": "assistant",
    "content": "<think>First, I need to search for the 2002 Oscar winning movie to find out its name. Then, I will search for Julianne Moore's role in that movie.</think>",
    "tool_calls": [
      {
        "id": "call_3ftpH-8kRFu_W06O8XJ82A",
        "index": 0,
        "type": "function",
        "function": {
          "name": "search",
          "arguments": "{\"query\": \"2002 Oscar winning movie\"}"
        }
      }
    ]
  },
  {
    "role": "tool",
    "tool_call_id": "call_3ftpH-8kRFu_W06O8XJ82A",
    "content": "<information>\n[Doc 1] Title: The Hours (novel)\nThe Hours is a 1998 novel written by Michael Cunningham. It won the 1999 Pulitzer Prize for Fiction, the 1999 PEN/Faulkner Award for Fiction, and was later made into an Oscar-winning 2002 movie of the same name starring Nicole Kidman, Meryl Streep and Julianne Moore.\n[Doc 2] Title: Leo Sidran\nLeo Sidran is a musician, composer, performer, and producer whose credits include co-producing the Oscar-winning song \"Al Otro Lado Del Rio\" for the soundtrack to the movie \"The Motorcycle Diaries\".\n[Doc 3] Title: Oscar and Lucinda (film)\nOscar and Lucinda is a 1997 British-Australian-American romantic drama film directed by Gillian Armstrong and starring Cate Blanchett, Ralph Fiennes, Ciarán Hinds and Tom Wilkinson. It is based on the 1988 Booker Prize-winning novel \"Oscar and Lucinda\" by Peter Carey. In March 1998, the film was nominated at the Academy Awards for the Best Costume Design.\n</information>"
  },
  {
    "role": "assistant",
    "content": "<think>From the search results, I found that the 2002 Oscar winning movie is \"The Hours\". Now, I need to find out the role Julianne Moore played in this movie.</think>",
    "tool_calls": [
      {
        "id": "call_e3V9W-NLQNuR39h9H2VvWA",
        "index": 0,
        "type": "function",
        "function": {
          "name": "search",
          "arguments": "{\"query\": \"Julianne Moore The Hours role\"}"
        }
      }
    ]
  },
  {
    "role": "tool",
    "tool_call_id": "call_e3V9W-NLQNuR39h9H2VvWA",
    "content": "<information>\n[Doc 1] Title: The Hours (novel)\nThe Hours is a 1998 novel written by Michael Cunningham. It won the 1999 Pulitzer Prize for Fiction, the 1999 PEN/Faulkner Award for Fiction, and was later made into an Oscar-winning 2002 movie of the same name starring Nicole Kidman, Meryl Streep and Julianne Moore.\n[Doc 2] Title: Julianne Moore\nJulianne Moore (born Julie Anne Smith
```
