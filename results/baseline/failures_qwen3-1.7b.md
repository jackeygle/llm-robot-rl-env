# Failure analysis: `outputs/eval/baseline/qwen3-1.7b`

| outcome | count | share |
|---|---|---|
| wrong_answer | 134 | 93% |
| format_error | 6 | 4% |
| pass | 2 | 1% |
| no_submission | 2 | 1% |

## Wrong answers (134): what happened on the maps

| episode outcome | maps |
|---|---|
| timeout | 510 |
| controller_error | 391 |
| collision | 135 |
| reached | 12 |

## Format errors by rule

| rule | count |
|---|---|
| syntax error | 6 |

Truncated completions (hit max tokens): 2; no_submission among them: 2 of 2.

## Per task outcome mix

| task | pass | wrong | timeout | format | none |
|---|---|---|---|---|---|
| t01_open | 1 | 7 | 0 | 0 | 0 |
| t02_side_obstacles | 1 | 7 | 0 | 0 | 0 |
| t03_small_blocker | 0 | 7 | 0 | 1 | 0 |
| t04_blocker | 0 | 6 | 0 | 2 | 0 |
| t05_sparse | 0 | 8 | 0 | 0 | 0 |
| t06_dense | 0 | 8 | 0 | 0 | 0 |
| t07_wide_gap | 0 | 8 | 0 | 0 | 0 |
| t08_narrow_gap | 0 | 8 | 0 | 0 | 0 |
| t09_u_trap | 0 | 8 | 0 | 0 | 0 |
| t10_double_wall | 0 | 8 | 0 | 0 | 0 |
| t11_limited_sparse | 0 | 8 | 0 | 0 | 0 |
| t12_limited_dense | 0 | 6 | 0 | 1 | 1 |
| t13_limited_u_trap | 0 | 8 | 0 | 0 | 0 |
| t14_low_accel | 0 | 8 | 0 | 0 | 0 |
| t15_tight_time | 0 | 6 | 0 | 2 | 0 |
| t16_diff_open | 0 | 7 | 0 | 0 | 1 |
| t17_diff_dense | 0 | 8 | 0 | 0 | 0 |
| t18_diff_u_trap | 0 | 8 | 0 | 0 | 0 |

## Examples

**format_error** (t03_small_blocker #2): syntax error line 49: unterminated string literal (detected at line 49)

```
```python
from dataclasses import dataclass
from typing import Tuple, List, Dict
from collections import deque

@dataclass
class RobotState:
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    goal: Tuple[float, float]
    arena_size: float
    robot_radius: float
    goal_radius: float
    max_speed: float
    max_accel: float
    dt: float
    step: int
    max_steps: int
    sensing_range: float

def control(obs: Dict[str, any]) -> Tuple[float, float]:
    # Extract relevant parameters from the observation
    position = obs["position"]
    velocity = obs["velocity"]
```

**format_error** (t04_blocker #1): syntax error line 42: unterminated string literal (detected at line 42)

```
```python
from dataclasses import dataclass
from typing import List, Tuple
import math

@dataclass
class RobotState:
    position: List[float]
    velocity: List[float]
    goal: List[float]
    obstacles: List[dict]
    arena_size: float
    robot_radius: float
    goal_radius: float
    max_speed: float
    max_accel: float
    dt: float
    step: int
    max_steps: int

def control(obs: dict) -> Tuple[float, float]:
    robot_state = RobotState(
        position=obs["position"],
        velocity=obs["velocity"],
        goal=obs["goal"],
        obstacles=obs["obstacles"],
        arena_siz
```

**format_error** (t04_blocker #2): syntax error line 43: unterminated string literal (detected at line 43)

```
```python
from dataclasses import dataclass
from typing import Tuple, List, Dict
from collections import deque
import math

@dataclass
class RobotState:
    position: Tuple[float, float]
    velocity: Tuple[float, float]
    goal: Tuple[float, float]
    obstacles: List[Dict]
    arena_size: float
    robot_radius: float
    goal_radius: float
    max_speed: float
    max_accel: float
    dt: float
    step: int
    max_steps: int

def control(obs: dict) -> Tuple[float, float]:
    state = RobotState(
        position=obs["position"],
        velocity=obs["velocity"],
        goal=obs["goal"],
```

**no_submission** (t12_limited_dense #4): no code found

```
```python
from dataclasses import dataclass
from typing import List, Dict, Tuple
import math

@dataclass
class Obstacle:
    type: str
    center: List[float]
    radius: float

@dataclass
class Arena:
    size: float

@dataclass
class Robot:
    position: List[float]
    velocity: List[float]
    goal: List[float]
    radius: float
    goal_radius: float
    max_speed: float
    max_accel: float
    dt: float
    step: int
    max_steps: int

def control(obs: dict) -> Tuple[float, float]:
    arena_size = obs["arena_size"]
    robot_radius = obs["robot_radius"]
    goal_radius = obs["goal_rad
```

**no_submission** (t16_diff_open #2): no code found

```
```python
from dataclasses import dataclass
from typing import List, Dict, Tuple
import math

@dataclass
class RobotState:
    x: float
    y: float
    heading: float
    omega: float
    max_speed: float
    max_accel: float
    max_turn_rate: float
    max_ang_accel: float
    step: int
    max_steps: int
    goal: Tuple[float, float]
    goal_radius: float
    arena_size: float
    robot_radius: float
    sensing_range: float
    obstacles: List[Dict[str, float]]

def control(obs: dict) -> Tuple[float, float]:
    # Extract relevant parameters from the observation
    position = obs["posit
```
