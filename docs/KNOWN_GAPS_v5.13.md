# AutoVision v5.13.0: known gaps and issues

Written for evaluators, with a focus on exotics, supercars and factory variants. It covers what we know today and is not exhaustive. For general limits see the [model card](MODEL_CARD.md); for every supported vehicle see [`class_mapping.json`](../models/v5.13.0/class_mapping.json).

## The main thing to know

The model can only answer with a car on its list. A car that is not on the list is often given the name of its closest relative, **sometimes with very high confidence**. A confidence threshold alone will not catch these cases, so check the list before scoring a photo as right or wrong.

## Cars that are not covered and get a wrong name

Seen in our own tests:

| Car in the photo | Usual answer in v5.13.0 |
|---|---|
| Ferrari 458 Italia | 488 GTB |
| Ferrari Enzo | 488 or F8 Tributo (seen in a small number of tests) |
| Porsche 718 Cayman GT4 RS | 718 Cayman GT4 |
| Porsche Boxster (981) | 718 Spyder, 718 Boxster or 718 Cayman GT4 |
| Lamborghini Gallardo | Aventador, sometimes Temerario or Huracán |
| Bugatti Veyron | Chiron |
| Bentley Continental GT (first generation) | second or third generation |
| Maserati GranTurismo (2007) | current GranTurismo |
| Lotus Evora (2009) | later Evora |
| Tesla Roadster (first generation) | second-generation Roadster |

Also not covered: Porsche 911 (997) and Carrera GT; Ferrari F430; Lamborghini Murciélago; McLaren 650S and 675LT; Pagani Zonda; every Koenigsegg except the Agera.

## Factory variants

- Some variants have their own entry (488 Pista, Huracán STO and Tecnica, 911 GT3 and GT3 RS). Many do not, and come back as the base car or a close relative.
- **Aventador SVJ and 812 Competizione** have their own entries, but their training photos included other models. Treat these two answers with caution.
- Trim, engine and drivetrain are not identified unless they have their own entry.

## Older and newer generations mixed

Some entries were trained with photos of the previous generation mixed in, so the returned generation and years can be wrong. Affected entries include Porsche 911 (991.1), Panamera (971) and Cayenne (958 facelift); Audi R8 (second generation); Corvette C7; Aston Martin Vantage (2018); Rolls-Royce Phantom VIII; Bentley Flying Spur (third generation).

Outside exotics: the BMW 5 Series E60 is usually returned as the F10, and the third-generation Ford Ranger is often returned as the fourth.

## Modified cars

We have not measured accuracy on modified cars separately. Feedback on wraps, widebody kits and aftermarket bumpers is especially useful.

## Photos

Expect weaker results on interiors, close-ups, heavy occlusion, night shots, renders and photos with several cars in frame.

## What we are working on

The next version is being prepared with cleaner training photos and more generations, including the Ferrari 458, Lamborghini Gallardo, Bugatti Veyron and Porsche 911 (997). The final list is not locked.

## Reporting a wrong answer

Send the photo (or a description), the correct car, and the full API response including `model_version` and `predictions`.
