# What changes between surveys?

The [multisite study](../validation/isonees/REPRODUCE.md) follows a robot
from its first survey through two wipes and one shield placement. Each
operation starts from the physical state left by the preceding action.
The same mesh, cartridge poses and shielding geometry determine the next
detector response.

| Action | State carried forward | How to check it |
| --- | --- | --- |
| Wipe | Activity on each contacted triangle and on the tool | Integrate the recorded contacts and check the activity balance. |
| Release a cartridge | Activity at its moving source position | Require release, containment and sustained floor support before crediting the assigned bay. |
| Place the screen | Settled pose of its sheet, frame and handle | Reconstruct the vertices used for transport and check support and stability. |
| Pick up the spare | New contact surface, previous load still in its bay | Check the grip, lift and separate inventories. |
| Survey | Expected rates and sampled counts over the same 20 s | Compare midpoint rates with a fresh scene and window changes with Geant4. |

## Reading the comparisons

A contact offset tests how the location and amount of residual contamination
affect the next survey. A separate release offset tests shielding with the
first load fixed. The net change compares the second delivery with the
initial survey. Each operation also has a local baseline immediately
before it. The [interactive example](https://moeuu.github.io/RadInterAct/#demo)
shows the five windows for a four-room run.

Geant4 checks photon transport for the recorded source and material states.
The removal parameters and detector response are simulation inputs. Field
predictions would require characterization of the actual tool, substrate
and detector. The [mechanical checks](../examples/pad_exchange) and
[transport comparisons](../validation/isonees/REPRODUCE.md#reading-the-results)
address separate parts of that chain.
