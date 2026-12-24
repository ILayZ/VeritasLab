Обратный эксперимент • Холмс • 23 декабря 2026
python rank.py затем python verify.py (numpy, pandas). Вход features.csv содержит измерения всех окон из ранее извлечённых сигналов. Список диапазонов находится в rank.py. Время в секундах WSJ с начала записи, CNBC с 26-й минуты эфира (к отметкам YouTube приближённо отнять 26 секунд).
WSJ https://archive.org/details/youtube-MBs-oj7U-bo
CNBC https://archive.org/details/CNBC_20151015_220000_Mad_Money
Цели https://x.com/sobradob/status/2133279679331373204

Взяты длинные ответы, исключены вопросы и короткие перебивки. Кадры лица фильтровались по размеру и положению. F0 в Гц, spread — P90−P10, level — RMS в dBFS, voiced и quiet — проценты отсчётов с тоном и с RMS ниже −40 dBFS. Признаки лица — средние коэффициенты MediaPipe и диапазон относительного поворота головы. Для каналов отдельно рассчитан средний квадрат отклонений от медианы в единицах 1,4826 MAD с отсечением ±4. Корень из взвешенной суммы даёт score. Вес лица WSJ 50%, CNBC 25%, при покрытии меньше 80% — ноль и весь вес у голоса. Низкое разрешение CNBC ограничивает надёжность. drivers показывает три самых больших по модулю стандартизованных отклонения без учёта весов.
all.csv — окна по 5 с с шагом в секунду. score.csv — основной рейтинг после удаления пересечений в порядке убывания оценки. audio.csv — сортировка по audio с тем же отбором (столбец score сохраняет исходную совместную оценку). Ранг первого совпадения по 50% покрытия вычисляет verify.py. NaN означает отсутствие совпадений. Результат исследовательский, автор знал цели заранее, порогов правдивости нет.
SEC §§29,36,79–82 https://www.sec.gov/files/litigation/complaints/2018/comp-pr2018-41-theranos-holmes.pdf
Апелляция с. 10–11 https://cdn.ca9.uscourts.gov/datastore/opinions/2025/12/22/23-1040.pdf
FDA https://www.accessdata.fda.gov/cdrh_docs/reviews/k143236.pdf
Суд https://holmes.courtdaemon.com/trial/day/24/lisa-peterson-video-evidence-and-materiality-hearing/
https://holmes.courtdaemon.com/trial/day/38/elizabeth-a-holmes-continued-2/
https://holmes.courtdaemon.com/trial/day/42/elizabeth-a-holmes-continued-5/
https://holmes.courtdaemon.com/evidence/trial/november-2013-theranos-website-fingersticks-emails/
