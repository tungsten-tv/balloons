# How many balloons lift a house?

The simulation behind our balloon video on the channel [Tungsten](https://www.youtube.com/@tungsten-tv).

![A bunch of millions of party balloons over a small wooden house](images/house.jpg)

One party balloon lifts about 10 grams, so it looks like simple division: 70 kg is 7,000 balloons, a 1,200 kg car is
120,000. But every balloon needs a string, and the bigger the bunch, the longer the strings. This code simulates every
balloon in the bunch, up to 2 million of them, to find out what the strings cost.

## Try it

You need Python 3.11 to 3.13.

```
pip install -r requirements.txt

python runs.py need          # how many balloons for a person, a car, a house (instant)
python cloud.py settle 20622 # settle the 20,622 balloons drawn for the film Up (a few seconds)
python cloud.py table        # bunches of 100 to 400,000: size, strings, lift (about a minute)
python shape.py              # bunches up to 2 million, and the formula they follow (about 3 minutes)
python plot.py               # draw it: out/lift.png
python runs.py one           # one balloon let go on a very long ribbon (about a minute)
```

`runs.py` also has the runs the video animates (`person`, `film`, `car`, `sag`, ...). They save every balloon's path
to `out/`, and the biggest takes a few hundred megabytes.

![What a bunch on ribbon can lift: it rises, peaks at about 1,585 kg, and falls to nothing at 1.6 million balloons](images/lift.jpg)

## How it works

Each balloon is a soft ball 30 cm across ([`cloud.py`](cloud.py)). It pushes up, pushes its neighbours apart, and is
held by its own string to one point, the knot. Each string is as long as its balloon needs to reach its place in the
bunch. A balloon lifts 10 g after its own rubber, minus the weight of its string. Curling ribbon weighs 0.33 g a metre,
and sewing thread 0.027 g.

The bigger the bunch, the farther its outer balloons sit from the knot. [`shape.py`](shape.py) settles bunches from
1,000 to 2 million balloons and fits their mean string: 1.82 m + 0.244 m × (number of balloons)^⅓, within 3 cm for
every bunch. [`runs.py need`](runs.py) uses that to find the fewest balloons for each weight.

## Does it match a real flight?

In March 2011, a National Geographic team flew a small, light house on 300 weather balloons, each 2.4 m tall. The
report says house and balloons stood about 30 m (100 feet) tall. Our 300 weather balloons settle into a bunch 24.8 m
from the knot to the top (`python runs.py real`). Over a house of that size, with a 2.5 m gap that we chose (the report
doesn't give it), that's about 31 m.

## What we found

| Weight | "On paper" (10 g a balloon) | On ribbon, simulated |
|---|---|---|
| A person, 70 kg | 7,000 balloons | 9,063 balloons (7,000 lift about 55 kg) |
| A small car, 1,200 kg | 120,000 balloons | 297,505 balloons (120,000 lift about 650 kg) |
| A small wooden house, 25 tonnes | 2.5 million balloons | never |

- **On ribbon there's a ceiling.** The most any bunch lifts is about 1,585 kg, at about 675,000 balloons. From about
  1.6 million balloons on, nothing is left: all the lift goes into holding up the ribbons.
- **On thread, the house needs 2,769,449 balloons.** Tying one every ten seconds, day and night, takes 320 days.
- **The 20,622 balloons drawn for *Up*** lift 148 kg on ribbon: about two people.
- **One balloon on a very long ribbon** stops climbing when about 30 m of ribbon hangs under it: 10 g of lift
  ÷ 0.33 g a metre.
- **It depends on the ribbon.** At 0.25 g a metre the most is about 3,900 kg, and at 0.40 g about 840 kg. The house
  stays far out of reach either way. The car's number does change.

## What it gets wrong

- **No wind, no tangled strings, no popping or leaking balloons, and no thinner air higher up.** All of these make it
  harder.
- **Every balloon is tied to one point.** Balloons tied to other balloons, or bigger balloons, are a different problem,
  and real balloon flights use both.
- **The weights are ours:** a 70 kg person, a 1,200 kg car, and a 25 tonne house, the top of the range the Royal
  Society of Chemistry gives for a wooden house.

## What isn't here

The video's pictures were made from these runs in Blender. Our rendering tools and the house, car and person models
aren't part of this repository.

## Sources

- One balloon's lift: Royal Society of Chemistry, [House party: could you float a house with helium balloons?](https://edu.rsc.org/feature/house-party-could-you-float-a-house-with-helium-balloons/3007368.article)
- The house that flew, 2011: [phys.org](https://phys.org/news/2011-03-house-balloons-flies-world-video.html)
- The 20,622 balloons of *Up*: [njohnston.ca](https://njohnston.ca/?p=329)
- Ribbon weight: a 500 m roll of 5 mm curling ribbon weighs 166 g ([shop listing](https://www.ribbonwriter.com/product/blue-5mm-curling-ribbon-500m-roll/))
- Thread weight (tex): [Properties of sewing thread](https://sewingmachineman.substack.com/p/properties-of-sewing-thread)

The facts in the video and their sources are in its description.

## Licence

The code is under the [MIT licence](LICENSE). The picture of the house is from the video, © Tungsten.
