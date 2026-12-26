# Работа с GPU-сервером lpml

## Проверка сервера

Из PowerShell в корне локального репозитория можно за одно подключение
проверить версию кода, место на диске, GPU, процессы и последние каталоги Run.

```powershell
@'
cd ~/lle-solver
git rev-parse HEAD
git --no-optional-locks status --short --branch
df -h .
nvidia-smi --query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
ps -u "$(id -u)" -o pid,ppid,etime,args | grep -E '[l]le.cli pinn|[p]ython .*scripts/.*pinn|[b]ash .*runs/' || true
ls -dt runs/20*/ 2>/dev/null | head -5
'@ | ssh -o BatchMode=yes -o ConnectTimeout=10 lpml 'tr -d "\r" | bash -se'
```

В таком блоке PowerShell оставляет переменные Bash без подстановки, а
`tr` убирает возвраты каретки Windows. Bash завершит блок при ошибке
обычной команды. Если SSH вернул ошибку, проверь `$LASTEXITCODE`.

Остальные блоки Bash можно выполнить в интерактивной сессии `ssh lpml`
или подставить в этот шаблон между `@'` и `'@`. В каждом новом подключении
заново перейди в проект и задай нужные переменные. Для Python используй
[окружение проекта](../../../../environment.yml).

```bash
cd ~/lle-solver
source /opt/miniconda3/etc/profile.d/conda.sh
conda activate a.gemuzov
export PYTHONPATH="$PWD/src" DDE_BACKEND=pytorch
python -m lle.cli pinn --help
```

## Как найти активное обучение

Сопоставь UUID из первой таблицы `nvidia-smi` с PID из второй. По PID найди
команду Python в выводе `ps`. У фоновых цепочек посмотри также родительский
процесс (PPID) и его `run.sh`. В скрипте видны условия ожидания, следующие
горизонты и выбранная карта. Проверяй их перед тем, как занимать свободный GPU.

В корне проекта на сервере подставь PID своего процесса вместо `PID_PYTHON`.

```bash
pid=PID_PYTHON
ps -p "$pid" -o pid,ppid,etime,args
log=$(readlink "/proc/$pid/fd/1")
printf '%s\n' "$log"
if test -f "$log"; then
    grep -m1 '^Запуск: ' "$log" || true
    tail -n 5 "$log"
fi
```

Подставь найденный ID вместо `RUN_ID`. Если процесс уже завершился,
найди лог по строке запуска в каталогах заданий и в корне проекта.

```bash
id=RUN_ID
run="runs/$id"
grep -Fl -- "Запуск: $id" runs/.pinn*/*.log ./*.log 2>/dev/null || true
cat "$run/metadata.json"
echo
cat "$run/parameters.yaml"
if test -f "$run/sampling.csv"; then tail -n 1 "$run/sampling.csv"; fi
```

- Текущий шаг ищи в логе. У RAD первый столбец `sampling.csv` показывает
  шаг последней записанной перевыборки точек. Файл обновляется при сохранении
  чекпоинта. Итоговый `losses.csv` записывается в конце обучения.
- `running` может остаться после аварии. Проверь процесс и обновление лога.
  Наличие файла `run.lock` само по себе ничего не говорит о блокировке.
- Для оценки времени до конца возьми два наблюдения с известным интервалом.
  Раздели число оставшихся шагов на наблюдаемую скорость в шагах в секунду.

## Выбор режима

| Задача | Аргументы после `pinn` | Результат |
| --- | --- | --- |
| Начать с нуля | `train --config CONFIG.yaml` | Новый Run |
| Восстановить прерванное обучение | `resume RUN_ID` | Тот же Run с последнего `checkpoint.pt` |
| Добавить N шагов с состоянием Adam | `extend RUN_ID --steps N` | Дочерний Run, `parent_mode=extend` |
| Перенести веса на другой горизонт | `transfer RUN_ID domain.time_end=6 training.iterations=1000000` | Дочерний Run, `parent_mode=init`, новый Adam и счетчик шагов |

Для `extend` можно добавить `--from-step 1000000`, если существует
`checkpoints/step_001000000.pt`. Команда `transfer` читает родительский
`checkpoint.pt`. Без `--config` она берет параметры родителя с заданными
переопределениями. При `--config` основой становится указанный YAML.
Проверь диапазоны `pulse_ranges` и частоту снимков при смене конфигурации.

Если нужны финальные веса, проверь статус `complete` и ожидаемый шаг.
Для точной проверки задай `id` родителя и выполни в окружении проекта
на сервере следующий блок. Он читает чекпоинт на CPU.

```bash
python - "$id" <<'PY'
import sys
from lle.runs.checkpoint import load_checkpoint
from lle.runs.runs import get_run

run = get_run(sys.argv[1])
state = load_checkpoint(run.path / "checkpoint.pt")
print(run.load_metadata()["status"], state["train_state"]["step"])
PY
```

## Фоновый запуск

1. Сравни локальный `git rev-parse HEAD` с серверным. При расхождении проверь
   изменения в `src/`, скрипте и YAML. Для обновления чистой ветки из ее
   upstream используй `git pull --ff-only`, когда задача требует обновления
   и оно не затронет действующие цепочки. CLI PINN требует чистого дерева,
   включая неотслеживаемые файлы. Логи и временные задания храни в `runs/`.
2. Оцени объем снимков по размеру аналогичного `checkpoint.pt` и числу
   сохранений. Каждый архивный снимок содержит полное состояние обучения.
3. Выбери физический индекс GPU. При видимости одной карты PyTorch может
   показать `cuda:0` и для физической карты 1. Сверяй PID и UUID.
4. Для готовой серии из [pinn_time_transfer.py](../../../../scripts/pinn_time_transfer.py)
   сначала проверь план командой `python scripts/pinn_time_transfer.py --dry-run`.
   У этой серии свои горизонты и конфигурация. Для продолжения серии укажи
   `--from-run RUN_ID`.

Пример ниже **запускает обучение** из [amplitude.yaml](../../../../experiments/11_pinn-pulse-parameters/amplitude.yaml).
Выполняй его в Bash после активации окружения. Замени номер GPU и массив
`args` на нужный режим из таблицы.

```bash
(
set -e
gpu=1
args=(train --config experiments/11_pinn-pulse-parameters/amplitude.yaml)
mkdir -p runs
job=$(mktemp -d runs/.pinn.XXXXXXXX)
CUDA_VISIBLE_DEVICES="$gpu" nohup python -u -m lle.cli pinn "${args[@]}" \
    > "$job/training.log" 2>&1 < /dev/null &
pid=$!
printf 'PID=%s log=%s/training.log\n' "$pid" "$job"
)
```

После запуска проверь процесс и лог, как описано выше. Запись PID подтверждает
только создание фонового процесса. В логе должны появиться ID, устройство
и первые шаги. Для дочернего запуска сверь `parent_run_id`, `parent_step`
и `parent_mode` в `metadata.json`. Если связь оборвалась, проверь уже
созданное задание перед повтором.

## Копирование результатов

Для завершенного Run из PowerShell в корне локального проекта укажи ID.
Пример создает новый каталог и копирует файлы для анализа и загрузки
финальной сети. Если каталог уже есть, сначала сравни его содержимое.

```powershell
$runId = 'RUN_ID'
$dest = "runs/$runId"
New-Item -ItemType Directory -Path $dest -ErrorAction Stop | Out-Null
foreach ($file in 'metadata.json','parameters.yaml','losses.csv','field_evolution.npz','model.pt') {
    scp -o BatchMode=yes "lpml:lle-solver/runs/$runId/$file" "$dest/"
    if ($LASTEXITCODE -ne 0) { throw "Copy failed for $file" }
}
```

Для продолжения обучения нужен также `checkpoint.pt`. Для оценки отдельного
снимка скопируй нужный файл из `checkpoints/` с сохранением относительного
пути. Перед копированием всей серии оцени ее размер через `du -sh`.
