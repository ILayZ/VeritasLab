Holmes • 24.12.2026 • ретроспективный эксперимент
Review.csv — 40 мест основных рейтингов, комментарии по 33 разным окнам. Начала CNBC относятся к записи с 26-й минуты эфира, ссылки YouTube приблизительны (минус 26 с). Голос и мимика получены ранее на CPU, повторный расчёт начинается с измерений. Для повтора в каталоге запустить python run.py с numpy и pandas. input.csv и cues.csv — вход, буквенные рейтинги common — на общих 358 окнах, full — максимум доступных данных (B всегда только 358). Дополнительные столбцы прежнего расчёта score и drivers не участвуют.
A и B — средние квадраты отклонений от медианы интервью в единицах 1,4826 MAD с отсечением ±4. A: F0, spread, level, voiced, quiet. B: mouthSmile, mouthPress, eyeBlink, browDown, eyeLookDown, browOuterUp, jawOpen, turnRange. Исходная нормировка сделана до пересечения выборок. 
C — код lexical.py для лексических признаков, каждому окну сопоставлен вопрос по ручным границам ответов. Английские автосубтитры YouTube приведены к нижнему регистру, внутри строки слова распределены равномерно до начала следующей. Для повтора предоставлены признаки без расшифровок. Категоричность, потенциальная смена темы и метрики по два балла, усилители и время по одному, плюс расстояние Жаккара. Правила выбраны после ознакомления с интервью. Ошибки ASR и привязки слов вероятны. D — среднее процентильных рангов доступных каналов. Пять секунд с шагом в секунду, после выбора максимума исключаем пересечения в том же интервью. При равенстве алфавитный порядок источника, затем более раннее окно.
Порог попадания 50% длительности фразы. Цели WSJ 197.6955–203.2285 с, CNBC 467.698875–472.598875 с. 10 длинных блоков ответов в исходном отборе. Три повода проверить (метрика, срок, FDA) выделены качественно после расчёта, без учёта повторов. Они не являются эталонной разметкой лжи. У других окон есть разные уровни контекстной связи. Иски и позиции сторон не равнозначны судебным выводам.
SEC https://www.sec.gov/files/litigation/complaints/2018/comp-pr2018-41-theranos-holmes.pdf
CA9 https://cdn.ca9.uscourts.gov/datastore/opinions/2025/12/22/23-1166.pdf
FDA https://www.accessdata.fda.gov/cdrh_docs/pdf14/K143236.pdf
Dates https://holmes.courtdaemon.com/evidence/trial/edison-test-dates-letter-september-23-2015/
10506 https://files.cand.uscourts.gov/files/18-CR-258%20USA%20v.%20Holmes/Trial%20Exh.%2010506/Trial%20Exh.%2010506%20Email.pdf
7365 https://holmes.courtdaemon.com/evidence/trial/november-2013-theranos-website-fingersticks-emails/
D24 https://holmes.courtdaemon.com/trial/day/24/lisa-peterson-video-evidence-and-materiality-hearing/
D38 https://holmes.courtdaemon.com/trial/day/38/elizabeth-a-holmes-continued-2/
D42 https://holmes.courtdaemon.com/trial/day/42/elizabeth-a-holmes-continued-5/
