# Hair and fur: guides, hair, shape, look

Fur on a body, a rug's pile, hair on a head. The groom chunks grow it as plain USD
`BasisCurves`, one chunk per step, so a change to one step cooks only that step and what
is below it.

```
Groom Guides ──► Groom Hair ──► Groom Clump ──► Groom Bend ──► Groom Curl ──► Groom Frizz ──► Groom Look
```

They are in
[`chunks/groom/`](https://github.com/HuginStudios/usd_chunks/tree/main/chunks/groom). The
shared code is in `groom_core.py` beside them; it isn't a chunk.

## The chain

| Chunk | What it does |
|---|---|
| **Groom Guides** | Grows guide strands evenly over every mesh under Surface, out along the normal and leaning along Flow. Each Key Guides row is a guide you style by hand, with move handles on its root, tip and bend; the guides within Influence take its shape. Writes linear `BasisCurves` (guide purpose) at Location. |
| **Groom Hair** | Fills in the dense hair between the guides, at Density strands per square unit, in three layers: a short undercoat, the main coat and a few long guard hairs. One `BasisCurves` prim per layer under Location. The strands are straight along the guides. |
| **Groom Clump** | Pulls the strands into clumps (locks), more toward the tip. Preserve Length keeps each strand as long as it grew. Records each strand's clump for the chunks below. |
| **Groom Bend** | Bends whole clumps sideways, in arcs or J hooks, neighbours together. |
| **Groom Curl** | Curls or waves each lock as one ringlet. |
| **Groom Frizz** | Frizzes the strands toward the tip, and leaves a share of them as loose strays. |
| **Groom Look** | The colour: a MaterialX `chiang_hair_bsdf` from melanin or any colour, darker roots and lighter tips, a few shades, and stripes or patches of a second colour. A viewport shows each strand's display colour. |

Clump, Bend, Curl, Frizz and Look are operators: each reads the strands at its Hair path
and writes them again. Stack them in any order, and as often as you like: big clumps, then
a curl, then small clumps inside them. Each has a checkbox per layer. Clump, Bend and Curl
work on the main coat by default; Frizz and Look on all three.

## From a script

Grow fur on a mesh at `/Body`:

```python
guides = scene.create.groom_guides(surface="/Body", spacing=0.8, length=1.0)
hair = scene.create.groom_hair(guides, guides="/Groom/Guides", density=40.0, segments=12)
clump = scene.create.groom_clump(hair)
curl = scene.create.groom_curl(clump, curl=0.1, curl_turns=2.0)
look = scene.create.groom_look(curl, shades=3)
```

The operators' Hair is Groom Hair's Location, `/Groom/Hair` by default.

## Settings to reach for

- **Groom Guides › Spacing, Length, Lean**: how many guides, how long, and how far they lie
  down. Flow Variation swirls them from place to place.
- **Groom Hair › Preview %**: grow only that share of the strands while you dial the look
  in; every chunk below cooks that much less. With Render Hair on, the full hair is grown
  as well, for a final render (render purpose), and the preview share is its proxy, which
  the viewport draws.
- **Groom Hair › Level of Detail**: LOD camera keeps fewer, wider strands far from a
  camera. Groom Look makes the widened strands rougher and see-through (LOD Soften, LOD
  Transparency), so they read like full detail.
- **Groom Hair › Segments**: curls need points. Give about six a turn.
- **Groom Hair › Tube Sides**: written as `primvars:aurora:curveSides`, the sides of the
  tube a renderer that draws curves as tubes makes of each strand.
