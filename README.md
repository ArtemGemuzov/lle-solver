# LLE-Solver

## Решение уравнения Лугиато–Лефевера

Решение уравнения Лугиато–Лефевера (LLE) методом Split-Step Fourier.

Постановка задачи:

$$
\begin{cases}
\displaystyle \frac{\partial \psi}{\partial t}
= F - (1 + i\delta)\psi
- i\frac{\beta_2}{2}\frac{\partial^2\psi}{\partial\theta^2}
+ i|\psi|^2\psi,
& \theta \in [-\pi, \pi), \quad t > 0, \\[0.5em]
\psi(\theta + 2\pi, t) = \psi(\theta, t),
& t \geq 0, \\
\psi(\theta, 0) = \psi_0(\theta),
& \theta \in [-\pi, \pi).
\end{cases}
$$

где:

- $\psi(\theta, t)$ — комплексное поле;
- $t$ — время;
- $\theta$ — угловая пространственная координата;
- $F$ — амплитуда внешней накачки;
- $\Delta$ — расстройка;
- $\beta_2$ — коэффициент дисперсии второго порядка.

## Модель Паскуази

Команда решает уравнения (S16)-(S17) для поля микрокольца и супермод
усиливающей петли методом расщепления Стрэнга. Быстрая координата
`x` имеет период 1, время измеряется в оборотах петли.

```bash
lle pasquazi solve equation.n=5
```

Для расчета с незакоммиченными изменениями добавьте `--allow-dirty`
к `lle ssfm solve` или `lle pasquazi solve`. Команда выполнит расчет и
сохранит Run. Поле `git_dirty` в `metadata.json` отражает фактическое
состояние рабочего дерева при создании запуска.

`equation.n=N` задает индексы супермод от `-N` до `N` включительно.
По умолчанию `N=0`, коэффициенты уравнения взяты из примера на рис. S3.
Начальное поле кольца задано гауссовым импульсом (`initial.amplitude`,
`initial.width`), все поля петли в начале равны нулю. Число точек задает
`num_points`, шаг и длительность расчета задают `solver.time_step` и
`solver.time_end`, интервал записи задает `recording.interval`.
`equation.detuning` задает частотный сдвиг Delta, `equation.fsr_mismatch`
задает рассогласование delta. [Статья Bao и соавторов](https://doi.org/10.1038/s41566-019-0379-5).

`lle.storage.load_pasquazi(run.path)` возвращает поле кольца `ring` и
комплексный массив `loop` с осями (время, супермода, координата).
Поле супермоды `q` доступно как `loop[:, q + N, :]`.
`lle.storage.load_evolution(run.path)` загружает только поле кольца.

## Установка и запуск

Все команды выполняются из корня проекта. `pyproject.toml` описывает зависимости,
`uv.lock` фиксирует их версии и источники, а `.venv` содержит установленные пакеты.

### Lock-файл

После изменения зависимостей в `pyproject.toml` обновите lock-файл командой `uv lock`.
Проверить его актуальность можно командой `uv lock --check`.

### Окружение

`uv sync --locked` создаёт или обновляет `.venv` по актуальному lock-файлу.
Для спектрального решателя и блокнотов выполните следующую команду.

```bash
uv sync --locked --extra notebooks
```

Для PINN на CPU и блокнотов используйте профиль `pinn`.

```bash
uv sync --locked --extra pinn --extra notebooks
```

Для PINN на NVIDIA с CUDA 12.8 и блокнотов используйте профиль `pinn-cuda`.

```bash
uv sync --locked --extra pinn-cuda --extra notebooks
```

Профили `pinn` и `pinn-cuda` взаимоисключающие. Для CUDA нужен совместимый
драйвер NVIDIA. `uv sync` без `--extra` устанавливает базовые зависимости
и удаляет пакеты дополнительных профилей из окружения.

### Команды lle

`uv run --locked` синхронизирует окружение и запускает команду.

```bash
uv run --locked lle ssfm solve
```

Для PINN сначала укажите бэкенд PyTorch в PowerShell.

```powershell
$env:DDE_BACKEND = 'pytorch'
```

Для обучения на CPU используйте профиль `pinn`.

```powershell
uv run --locked --extra pinn lle pinn train
```

Для обучения на NVIDIA используйте профиль `pinn-cuda`.

```powershell
uv run --locked --extra pinn-cuda lle pinn train
```

Если нужный профиль уже установлен, `--no-sync` запускает команду в текущем
окружении проекта без синхронизации.

```powershell
uv run --no-sync lle pinn train
```

По умолчанию PINN учитывает начальный гауссов импульс через штраф
(`network.initial_condition=soft`). Режим `hard` задает его точно в выходе сети.

```bash
lle pinn train network.initial_condition=hard
```

В режиме `hard` комплексное поле равно `psi0(theta) + (1 - exp(-t)) * N(theta,t)`,
где `t` - физическое время уравнения, а амплитуда и ширина гауссианы берутся
из `initial`. При `t=0` поле совпадает с заданным профилем при любых весах сети.
На кольце используется периодическое продолжение этой же гауссианы. Значения
на концах периода совпадают, а первые производные широкого импульса могут
заметно различаться. Обе компоненты штрафа в `losses.csv` сохраняются.

Запуск с заданным YAML, продолжение и перенос весов из активного окружения:

```bash
lle pinn train --config experiments/06_pinn-rad-sampling/rad_config.yaml
lle pinn resume RUN_ID
lle pinn extend RUN_ID --steps 80000
lle pinn transfer RUN_ID domain.time_end=4.5 training.iterations=20000
```

Для обучения одной сети на семействе гауссовых импульсов задайте
`pulse_ranges.amplitude` и/или `pulse_ranges.width` в YAML. Каждый диапазон
дает один дополнительный вход сети. Значения из `initial` задают импульс для
сохраненного `field_evolution.npz` и фиксируют параметры, для которых диапазон
не указан. Порядок физических столбцов в точке: `theta, t`, затем переменные
параметры в порядке `amplitude, width`.

```bash
lle pinn train --config experiments/11_pinn-pulse-parameters/amplitude.yaml
lle pinn transfer RUN_ID --config experiments/11_pinn-pulse-parameters/amplitude.yaml training.learning_rate=0.0001
lle pinn train --config experiments/11_pinn-pulse-parameters/amplitude.yaml "pulse_ranges.width=[0.30, 0.36]"
```

При переносе столбцы первого слоя для новых параметров получают нулевые веса.
Для предсказания другого импульса загрузите сеть и укажите значение каждого
переменного параметра из диапазона обучения. Пример для конфига по амплитуде:

```python
from lle.pinn.training import predict_evolution
from lle.workflows.pinn_gaussian.workflow import load_network

net = load_network(run_id)
field = predict_evolution(net, theta=theta, times=times, amplitude=1.55)
```

### Диагностика обучения PINN

По умолчанию дополнительные журналы отключены. Каждый блок `diagnostics`
включается отдельно. Чтобы записывать только поле в центре импульса через
каждые 100 шагов, достаточно команды

```bash
lle pinn train "diagnostics.probes.times=[0, 0.25, 1.48, 3.50, 3.79]"
```

Для [эксперимента 14](experiments/14_pinn-plateau/plateau.yaml) подготовлены
настройки пары запусков из эксперимента 9. При T = 5.5 дополнительная граница
в t = 5 позволяет сравнивать градиенты на одних и тех же физических интервалах.

```bash
lle pinn train --config experiments/14_pinn-plateau/plateau.yaml
lle pinn train --config experiments/14_pinn-plateau/plateau.yaml domain.time_end=5.5 "diagnostics.gradients.time_splits=[1, 3, 5]"
```

| Блок | Период в шагах Adam | Файл в каталоге запуска |
| --- | ---: | --- |
| `diagnostics.probes` | 100 | `probes.csv` содержит действительную и мнимую части поля, интенсивность и фазу в радианах при заданных `theta` и `times`. При нулевом поле фаза пропущена. |
| `diagnostics.gradients` | 1000 | `gradients.csv` содержит компоненты невязки, нормы градиентов, попарные косинусы, проекции на шаг оптимизатора и нормы моментов Adam. |
| `diagnostics.ssfm` | 5000 | `ssfm_errors.csv` содержит по каждому времени относительную L2-ошибку комплексного поля в процентах, долю квадрата ошибки из-за разности фаз и максимумы интенсивности PINN и SSFM. |

Период каждого блока задается полем `every_steps`. Поле и ошибка измеряются
на шаге 0 и после каждого кратного шага. Для семейства импульсов все три
журнала используют опорный импульс из `initial`. Эталон SSFM рассчитывается
один раз при запуске или продолжении обучения на собственной сетке
(`num_points`, `time_step`, `interval`). Он используется только для сравнения.
При совпадении полей `phase_fraction` равна нулю.

В строке `gradients.csv` для шага k градиенты измерены **до** обновления
весов, а `update_norm` и нормы моментов Adam относятся к самому шагу k.
Границы `time_splits` делят [0, T] на участки `pde_0`, `pde_1` и далее.
В каждом участке используется фиксированная сетка из `num_points` узлов
кольца и `times_per_band` середин временных ячеек.

- `mse_*` дает средние квадраты компонент без весов. Для градиентов
  вклад участка умножается на его длину, деленную на T, а вклад `ic`
  на `training.initial_weight`. Эти веса фиксированы и при адаптивном обучении.
- `train_grad_norm` измеряется на обучающей выборке. `probe_grad_norm`
  равна норме суммы градиентов на диагностической сетке.
  `cancellation_ratio` делит ее на сумму их норм. Чем ближе результат к нулю,
  тем сильнее компенсация. При нулевом знаменателе отношение и косинусы
  остаются пустыми.
- `dot_*_update` содержит скалярное произведение градиента на фактическое
  приращение весов. Положительный знак означает рост слагаемого в первом
  приближении.

Журналы дописываются во время обучения. При `resume` записи после последнего
чекпоинта отбрасываются. При `extend` история до выбранного шага копируется
из родительского каталога. При `transfer` запись начинается с шага 0.
Для переноса журналов на другой компьютер сохраняйте CSV вместе с чекпоинтом.

### Чекпоинты PINN

Оба параметра сохраняют полное состояние обучения, включая веса, состояние Adam,
обучающие точки и генераторы случайных чисел.

| Параметр | Что происходит каждые N шагов | По умолчанию |
| --- | --- | --- |
| `checkpoint.update_latest_every_steps=N` | Обновляется один файл `checkpoint.pt`. Команда `resume` продолжает прерванный запуск с последнего сохранения. | 1000 |
| `checkpoint.keep_snapshot_every_steps=N` | В каталоге `checkpoints/` остается отдельный файл с номером шага. К этому шагу можно вернуться для анализа или продолжить с него обучение в дочернем запуске. | Отключено |

Старые конфигурации и команды с ключами `checkpoint.every_steps` и
`checkpoint.archive_every_steps` продолжают работать. Новые запуски записывают
в `parameters.yaml` имена из таблицы.

Например, при таких настройках на шаге 9000 обновится `checkpoint.pt`. На шаге
10000 он обновится снова и появится `checkpoints/step_000010000.pt`. На шаге
11000 обновится только `checkpoint.pt`, а снимок шага 10000 останется доступен.

```bash
lle pinn train checkpoint.update_latest_every_steps=1000 checkpoint.keep_snapshot_every_steps=10000
lle pinn extend RUN_ID --from-step 10000 --steps 5000
```

Вторая команда продолжит обучение со снимка шага 10000 до шага 15000.
Для анализа этого же снимка в Python используйте `load_network(run, step=10000)`
из `lle.workflows.pinn_gaussian.workflow`. При разных интервалах `checkpoint.pt`
также обновляется на каждом архивном шаге, при смене стадии и в конце обучения.

В conda-окружении GPU-сервера доступны те же команды. Для конкретной серии
расчетов используйте ее скрипт, например
`python scripts/_run_pinn_sweep.py --dry-run`.
