# Smart Elevator — Destination Dispatch

Ex3, Introduction to Software Engineering (OOP/OOD), Ariel University.

End-to-end design of a smart elevator allocation system: simulator, allocation algorithm, and an ESP32 microcontroller connected to the PC simulator.
The goal is to minimize total waiting time (from the call until arrival at the destination floor).

## Repository layout
| Path | Content | Assignment item |
|---|---|---|
| `docs/01-problem.md` | Optimization problem definition | 2 |
| `docs/02-high-level.md` | High-level design (simulator, algorithm, ESP32, communication) | 3 |
| `docs/03-low-level.md` | Classes and public methods | 4 |
| `docs/04-allocation.md` | Allocation method | 5 |
| `config/simulation.json` | Simulation parameters | 6 |
| `src/elevator_sim/` | Request generator, simulator, GUI | 7, 8, 10 |
| `docs/05-testing.md` | Testing strategy | 9 |
| `esp32/` | ESP32 allocation firmware | 11 |
| `docs/06-conclusions.md` | Results summary | 12 |
| `tests/` | Automated tests | 9 |
| `data/` | Sample request lists and outputs | 7, 10 |

## Status
Work in progress.
