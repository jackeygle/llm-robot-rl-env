# Failure analysis: `outputs/eval/grpo_qwen3-4b/final`

| outcome | count | share |
|---|---|---|
| wrong_answer | 120 | 83% |
| pass | 22 | 15% |
| no_submission | 2 | 1% |

## Wrong answers (120): what happened on the maps

| episode outcome | maps |
|---|---|
| collision | 710 |
| reached | 185 |
| invalid_action | 48 |
| timeout | 17 |

## Format errors by rule

| rule | count |
|---|---|

Truncated completions (hit max tokens): 2; no_submission among them: 2 of 2.

## Per task outcome mix

| task | pass | wrong | timeout | format | none |
|---|---|---|---|---|---|
| t01_open | 8 | 0 | 0 | 0 | 0 |
| t02_side_obstacles | 8 | 0 | 0 | 0 | 0 |
| t03_small_blocker | 0 | 7 | 0 | 0 | 1 |
| t04_blocker | 0 | 8 | 0 | 0 | 0 |
| t05_sparse | 0 | 8 | 0 | 0 | 0 |
| t06_dense | 0 | 8 | 0 | 0 | 0 |
| t07_wide_gap | 0 | 8 | 0 | 0 | 0 |
| t08_narrow_gap | 0 | 7 | 0 | 0 | 1 |
| t09_u_trap | 0 | 8 | 0 | 0 | 0 |
| t10_double_wall | 0 | 8 | 0 | 0 | 0 |
| t11_limited_sparse | 0 | 8 | 0 | 0 | 0 |
| t12_limited_dense | 0 | 8 | 0 | 0 | 0 |
| t13_limited_u_trap | 0 | 8 | 0 | 0 | 0 |
| t14_low_accel | 0 | 8 | 0 | 0 | 0 |
| t15_tight_time | 0 | 8 | 0 | 0 | 0 |
| t16_diff_open | 6 | 2 | 0 | 0 | 0 |
| t17_diff_dense | 0 | 8 | 0 | 0 | 0 |
| t18_diff_u_trap | 0 | 8 | 0 | 0 | 0 |

## Examples

**no_submission** (t03_small_blocker #0): no code found

```
```python
import math
import numpy as np
from collections import deque

def control(obs: dict) -> tuple[float, float]:
    """
    Controller for a robot navigating a 2D arena with a small circular obstacle.
    """
    # Extract observation data
    position = np.array(obs["position"])
    velocity = np.array(obs["velocity"])
    goal = np.array(obs["goal"])
    obstacles = obs["obstacles"]
    arena_size = obs["arena_size"]
    robot_radius = obs["robot_radius"]
    goal_radius = obs["goal_radius"]
    max_speed = obs["max_speed"]
    max_accel = obs["max_accel"]
    dt = obs["dt"]
    sensi
```

**no_submission** (t08_narrow_gap #2): no code found

```
```python
import math
import numpy as np
from collections import deque

def control(obs: dict) -> tuple[float, float]:
    """
    Controller for a robot navigating a 2D arena with a wall and a narrow gap.
    """
    # Extract observation data
    position = np.array(obs["position"])
    velocity = np.array(obs["velocity"])
    goal = np.array(obs["goal"])
    obstacles = obs["obstacles"]
    arena_size = obs["arena_size"]
    robot_radius = obs["robot_radius"]
    goal_radius = obs["goal_radius"]
    max_speed = obs["max_speed"]
    max_accel = obs["max_accel"]
    dt = obs["dt"]
    sensing
```
