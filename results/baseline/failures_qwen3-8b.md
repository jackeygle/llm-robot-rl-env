# Failure analysis: `outputs/eval/baseline/qwen3-8b`

| outcome | count | share |
|---|---|---|
| wrong_answer | 115 | 80% |
| pass | 19 | 13% |
| no_submission | 8 | 6% |
| timeout | 1 | 1% |
| format_error | 1 | 1% |

## Wrong answers (115): what happened on the maps

| episode outcome | maps |
|---|---|
| collision | 410 |
| controller_error | 295 |
| timeout | 170 |
| reached | 45 |

## Format errors by rule

| rule | count |
|---|---|
| no top-level | 1 |

Truncated completions (hit max tokens): 8; no_submission among them: 8 of 8.

## Per task outcome mix

| task | pass | wrong | timeout | format | none |
|---|---|---|---|---|---|
| t01_open | 8 | 0 | 0 | 0 | 0 |
| t02_side_obstacles | 3 | 4 | 0 | 0 | 1 |
| t03_small_blocker | 0 | 8 | 0 | 0 | 0 |
| t04_blocker | 0 | 8 | 0 | 0 | 0 |
| t05_sparse | 0 | 8 | 0 | 0 | 0 |
| t06_dense | 0 | 5 | 1 | 0 | 2 |
| t07_wide_gap | 0 | 5 | 0 | 1 | 2 |
| t08_narrow_gap | 0 | 7 | 0 | 0 | 1 |
| t09_u_trap | 0 | 8 | 0 | 0 | 0 |
| t10_double_wall | 0 | 8 | 0 | 0 | 0 |
| t11_limited_sparse | 0 | 8 | 0 | 0 | 0 |
| t12_limited_dense | 0 | 8 | 0 | 0 | 0 |
| t13_limited_u_trap | 0 | 8 | 0 | 0 | 0 |
| t14_low_accel | 0 | 8 | 0 | 0 | 0 |
| t15_tight_time | 0 | 6 | 0 | 0 | 2 |
| t16_diff_open | 8 | 0 | 0 | 0 | 0 |
| t17_diff_dense | 0 | 8 | 0 | 0 | 0 |
| t18_diff_u_trap | 0 | 8 | 0 | 0 | 0 |

## Examples

**format_error** (t07_wide_gap #1): no top-level def control(obs)

```
```python
import math
import heapq
import numpy as np
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
from collections import deque

# Define constants
OBSTACLE_RADIUS = 0.1  # Default obstacle radius
OBSTACLE_HALF_SIZE = 0.1  # Default half size for box obstacles
ROBOT_RADIUS = 0.1  # Default robot radius
GOAL_RADIUS = 0.1  # Default goal radius
MAX_SPEED = 1.0  # Maximum speed
MAX_ACCEL = 1.0  # Maximum acceleration
DT = 0.1  # Default control period

@dataclass
class Point:
    x: float
    y: float

    def __sub__(self, other: 'Point') -> 'Point':
        retur
```

**no_submission** (t02_side_obstacles #6): no code found

```
```python
import math
import numpy as np
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
from heapq import heappush, heappop
from collections import deque

@dataclass
class Obstacle:
    type: str
    center: List[float]
    radius: float
    half_size: List[float] = None

def is_collision(robot_pos: List[float], robot_radius: float, obstacle: Obstacle, arena_size: float) -> bool:
    if obstacle.type == "circle":
        dx = robot_pos[0] - obstacle.center[0]
        dy = robot_pos[1] - obstacle.center[1]
        dist_sq = dx*dx + dy*dy
        return dist_sq < (ro
```

**no_submission** (t06_dense #1): no code found

```
```python
import math
import heapq
import numpy as np
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
from collections import deque

@dataclass
class Obstacle:
    type: str
    center: List[float]
    radius: float
    half_size: List[float] = None

def is_collision(robot_pos: List[float], robot_radius: float, 
                obstacle: Obstacle, arena_size: float) -> bool:
    robot_x, robot_y = robot_pos
    if obstacle.type == "circle":
        ox, oy = obstacle.center
        dx = robot_x - ox
        dy = robot_y - oy
        dist_sq = dx*dx + dy*dy
        re
```

**no_submission** (t06_dense #6): no code found

```
```python
import math
import numpy as np
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
from heapq import heappush, heappop
from collections import deque

@dataclass
class Obstacle:
    type: str
    center: List[float]
    radius: float
    half_size: List[float]  # only for boxes

def is_collision(robot_pos: List[float], robot_radius: float, obstacle: Obstacle) -> bool:
    dx = robot_pos[0] - obstacle.center[0]
    dy = robot_pos[1] - obstacle.center[1]
    dist_sq = dx*dx + dy*dy

    if obstacle.type == "circle":
        return dist_sq < (robot_radius + obstac
```

**timeout** (t06_dense #7): controller_timeout:8

```
```python
import math
import numpy as np
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
from heapq import heappush, heappop

@dataclass
class Obstacle:
    type: str
    center: List[float]
    radius: float
    half_size: List[float]  # only for boxes

def is_collision(robot_pos: List[float], robot_radius: float, 
                 obstacle: Obstacle, arena_size: float) -> bool:
    robot_x, robot_y = robot_pos
    if obstacle.type == "circle":
        ox, oy = obstacle.center
        dx = robot_x - ox
        dy = robot_y - oy
        dist_sq = dx*dx + dy*dy
```
