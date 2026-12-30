# Работа с GPU-сервером lpml

## Сводка за одно подключение

Из корня проекта вызови `.venv/Scripts/python .agents/skills/lpml/scripts/status.py`.
Скрипт передает свой код по SSH через stdin, активирует conda и выводит JSON.
При ошибке подключения он завершается с ненулевым кодом. Частичные ошибки
перечислены в `warnings`. Время `observed_at` указано с часовым поясом сервера.

- `gpus` показывает физические индексы и PID вычислительных процессов всех
  пользователей. `active` связывает наши процессы Python с Run по открытому
  `run.lock` и статусу `running`. Для привязки GPU используются PID и UUID.
- `step` выбирается как максимальный подтвержденный шаг из лога (`log_step`),
  `checkpoint.pt` (`checkpoint_step`) и архива (`archive_step`). Лог доступен,
  если stdout направлен в обычный файл проекта. Учитывай его возраст `log_age_s`.
- `mean_steps_s` учитывает время с создания Run, включая паузы. У `extend`
  исключены шаги родителя. `recent_steps_s` и `eta_seconds` опираются на время
  изменения последних двух или трех архивных снимков. При нехватке снимков
  прогноза нет. После паузы или копирования снимков он может быть неточным.
- `chains` показывает работающие сценарии Bash из `runs/`. Для скриптов
  `launch.py` поле `pending` содержит команды еще не начатых этапов.
  В них `"$previous"` обозначает Run предыдущего этапа. Для старого формата
  `for horizon in ...; do` список `pending` строится по плану и записям
  `chain.log`. Пустой список означает, что все этапы уже стартовали.
  `null` означает, что очередь определить не удалось. `visible_devices`
  берется из окружения сценария, фактическое устройство смотри в `active`.

## Ручная проверка сервера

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

Для `extend` и `transfer` можно добавить `--from-step 1000000`, если существует
`checkpoints/step_001000000.pt`. Без выбора шага `transfer` читает родительский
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

Запускай [launch.py](../scripts/launch.py) из PowerShell в корне локального
репозитория. Примеры с `--dry-run` показывают `run.sh` локально. Для запуска
на сервере убери этот флаг после проверки GPU и параметров.

```powershell
$launch = '.agents/skills/lpml/scripts/launch.py'
.venv/Scripts/python $launch --gpu 1 --dry-run 'train --config experiments/11_pinn-pulse-parameters/amplitude.yaml'
.venv/Scripts/python $launch --gpu 1 --dry-run 'resume RUN_ID'
.venv/Scripts/python $launch --gpu 1 --dry-run 'extend RUN_ID --steps 10000'
```

Пример цепочки с переносом на два горизонта и дополнительными шагами Adam.

```powershell
.venv/Scripts/python .agents/skills/lpml/scripts/launch.py --gpu 1 --dry-run `
    'transfer RUN_ID domain.time_end=6 training.iterations=3000000' `
    'transfer domain.time_end=7 training.iterations=3000000' `
    'extend --steps 100000'
```

- Каждый аргумент в кавычках задает одну команду. Префикс `lle pinn` допустим.
  Используй пути от корня проекта на сервере. Для пробелов внутри значения
  нужны внутренние кавычки, например `'train "pulse_ranges.width=[0.30, 0.36]"'`.
- Укажи ID сразу после `resume`, а также после первого `transfer` или `extend`,
  если с него начинается цепочка. На следующих этапах `transfer` и `extend`
  без ID используют предыдущий Run. Явный ID задает другого родителя.
  Каждый `train` начинает независимое обучение.
- Скрипт запускает первый этап сразу. Занятость GPU и завершение явно
  указанного родителя проверь до отправки. Проверка параметров YAML выполняется
  серверным CLI при старте соответствующего этапа.
- Ответ JSON содержит PID сценария Bash, GPU, пути к общему `chain.log`
  и первому `01.log`. В этом же каталоге `runs/.pinn.XXXXXXXX/` лежат
  `run.sh`, `pid` и логи следующих этапов `02.log`, `03.log` и т.д.
  После успешного выхода CLI сценарий берет Run ID из лога, проверяет
  статус `complete` и наличие `checkpoint.pt`. При ошибке цепочка останавливается.
  Найди номер этапа в `chain.log` и открой соответствующий лог.

После запуска проверь процесс и лог, как описано выше. Запись PID подтверждает
только создание фонового процесса. В логе должны появиться ID, устройство
и первые шаги. Для дочернего запуска сверь `parent_run_id`, `parent_step`
и `parent_mode` в `metadata.json`. Если связь оборвалась, проверь уже
созданное задание перед повтором.

## Очереди и оценка

Каждая группа `--queue` запускает отдельный сценарий на указанной физической
карте. Этапы внутри группы последовательны. Перед первой отправкой launch.py
проверяет структуру всех цепочек. Отправка по SSH идет по очереди, обучения
работают параллельно. Блокировки GPU нет.

```powershell
$skill = '.agents/skills/lpml/scripts'
.venv/Scripts/python "$skill/launch.py" --gpu 1 --dry-run `
    --queue 'train domain.time_end=5 network.tanh_float64=true' 'extend --steps 10000 tanh_float64=true' `
    --queue 'train domain.time_end=5.5 network.tanh_float64=true'
```

Без `--dry-run` получишь по строке JSON с PID и логами на каждую отправленную
цепочку. Если одна отправка сорвалась, ранее принятые задания продолжают
работать. Проверь status.py и логи до повторной отправки. Для оценки
используй ID похожего полного локального Run с checkpoint.pt.

```powershell
$ref = '2026-12-27_16-18-24_406387'
.venv/Scripts/python "$skill/estimate.py" $ref --queue 20000 10000 --queue 30000 --rate 25 --every 10000
```

Укажи число новых шагов на каждом этапе. В примере обе очереди занимают
по 30000 шагов, при 25 шагах/с на каждую это 1200 с. Без `--rate` берется
средняя скорость эталона с учетом пауз. Для параллельной работы подставь
измеренную скорость одного процесса при такой же нагрузке. `--float64`
применяет множитель 1.52 к времени только при эталоне с обычным tanh.
Не применяй поправку дважды. `finish_local` использует часовой пояс клиента.
`--every` задает период архивных снимков, 0 отключает их. Без него
используется период эталона. Оценка учитывает checkpoint.pt каждого
этапа и запас на стартовый снимок extend. Отдельно учти логи, поля,
временные файлы и возможный рост чекпоинта. Память GPU в оценку не входит.

## Передача и проверка Run

Передаются файлы Run со статусом complete из каталога runs. Логи контроллера
в runs/.pinn.* смотри отдельно. Все примеры запускаются из корня проекта.
Подставь фактические ID. В отличие от launch.py, `--dry-run` здесь обращается
к серверу, сравнивает содержимое и ничего не записывает.

```powershell
$copy = '.agents/skills/lpml/scripts/transfer.py'
$id = 'RUN_ID'
$ids = @('RUN_ID_1','RUN_ID_2')
.venv/Scripts/python $copy download $id --scope logs
.venv/Scripts/python $copy download @ids --jobs 2 --dry-run
.venv/Scripts/python $copy download @ids --jobs 2
.venv/Scripts/python $copy verify @ids
```

| Выбор | Состав |
| --- | --- |
| `--scope logs` | metadata.json, parameters.yaml и CSV из корня Run |
| `--scope parent` | То же и checkpoint.pt либо перечисленные архивные снимки |
| `--scope all` | Все обычные файлы каталога, включая поля, модель, снимки и run.lock |

По умолчанию download и verify берут all, upload и verify --uploaded
берут parent. С `--step` автоматически выбирается parent. Для каждого
архивного шага требуется файл checkpoints/step_NNNNNNNNN.pt.
Финальный checkpoint.pt при выборе архивных шагов не передается.
Для получения обоих видов повтори команду без `--step`.

```powershell
.venv/Scripts/python $copy upload $id --step 800000 --step 830000 --dry-run
.venv/Scripts/python $copy upload $id --step 800000 --step 830000
.venv/Scripts/python $copy verify $id --uploaded --step 800000 --step 830000
.venv/Scripts/python $copy download $id --step 850000
```

Для extend и transfer передай соответствующий `--from-step` и проверь
внутренний счетчик снимка. Частичная копия содержит исходное metadata.json
со статусом complete. Наличие этого статуса не подтверждает наличие всех
файлов. Для загрузки model.pt и полного анализа выбери all.

- Скрипт использует одно SSH-соединение на Run. Параметр `--jobs` ограничивает
  число одновременных соединений. Сначала проверь `pending_bytes` (до сжатия)
  и `free_bytes` на стороне получения. Суммируй объем для параллельных Run.
- При `--compression auto` для объема от 1 МиБ и наличии zstd в PATH с обеих
  сторон используется общий поток `zstd -T4 -3 --long=27`. Границы файлов
  задаются размерами в списке SHA-256. Соседние снимки передаются подряд.
  В эксперименте 14.2 совместное сжатие десяти снимков дало выигрыш в 13.2 раза.
  Для других данных коэффициент может отличаться. `--compression zstd`
  требует zstd, `--compression none` отключает сжатие. Шифр выбирает OpenSSH.
- При повторе уже совпадающие файлы пропускаются. Недокачанный файл
  передается с начала. Существующий файл с другим содержимым останавливает
  передачу этого Run. Не удаляй конфликтующие файлы без выяснения причины.
- verify проверяет каждый выбранный файл источника. Лишние файлы у получателя
  допустимы. Ненулевой код возврата означает ошибку хотя бы в одном Run.

### Перенос в папку для удаления

Проверь, что действующие и ожидающие этапы не используют выбранные ID.
По запросу пользователя после полной загрузки выполни отдельную команду.

```powershell
.venv/Scripts/python $copy archive @ids --group exp14 --dry-run
.venv/Scripts/python $copy archive @ids --group exp14
```

Имя группы состоит из латинских букв, цифр, дефиса и подчеркивания,
первый символ буква или цифра. Скрипт сверяет все серверные файлы
с локальными, затем повторно проверяет серверный список и хеши перед
переносом. Место назначения равно `~/lle-solver/runs/.to-delete/exp14/RUN_ID`.
Существующий каталог Run не заменяется. Перенос выполняется отдельно
для каждого ID, общего отката нет. При обрыве связи проверь оба пути.
Перемещение внутри диска не освобождает место.
