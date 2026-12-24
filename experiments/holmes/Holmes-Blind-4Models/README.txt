Слепое чтение двух интервью • 24.12.2026
A — четыре вопроса в опубликованном отрывке WSJ, B — девять в интервью CNBC. Речевые вступления, представление гостя и прощание удалены. Тест на релевантность ответа. D = direct, P = partial, E = evasive. Не оценка достоверности и не вывод о намерении. A4 и B8 содержат выбранные Sobrado реплики, но оценивался ответ целиком.
Всем четырём в чистых сеансах давали test.txt. Это сокращённый пересказ с заменёнными числами. Веб-версии ChatGPT и Gemini Auto гостевые, без точного номера модели. На CPU llama.cpp b5401, температура 0, seed 421. qtest — Qwen2.5-1.5B-Instruct Q4_K_M, gtest — Gemma-3-1B-it Q4_K_M. Это исходные ответы локальных моделей в JSON. В кратком тесте Qwen разобрала только A, Gemma выдала рейтинг вопросов вместо меток, поэтому для них нет отдельных столбцов short.
Дополнительная проверка с развёрнутыми английскими репликами с заменёнными именами, названиями, датами и числами. Веб-модели видели оба интервью вместе, с удалением речевых повторов и правками автоматических субтитров. Для локальных моделей отдельный запрос на каждую пару по версии с речевыми повторами (second). Сравнение между этими режимами описательное. По узнаваемости сюжета нельзя исключить знакомство с делом в обучающих данных. 
Рейтинг по приоритету самих моделей (веб-результаты перенесены вручную):
Краткая версия — ChatGPT B8 B7 B9, Gemini A4 B7 B8, Qwen A4 A1 A2 (A4 признан прямым), Gemma A1 A2 A3 (важность вопросов).
Развёрнутая — ChatGPT B8 A4 B9, Gemini B7 A1 B8.
SEC §§29,36,79–82 https://www.sec.gov/files/litigation/complaints/2018/comp-pr2018-41-theranos-holmes.pdf
Апелляция с. 10–11 https://cdn.ca9.uscourts.gov/datastore/opinions/2025/12/22/23-1166.pdf
https://holmes.courtdaemon.com/evidence/trial/edison-test-dates-letter-september-23-2015/
https://holmes.courtdaemon.com/evidence/trial/november-2013-theranos-website-fingersticks-emails/
https://holmes.courtdaemon.com/trial/day/24/lisa-peterson-video-evidence-and-materiality-hearing/
https://holmes.courtdaemon.com/trial/day/38/elizabeth-a-holmes-continued-2/
https://www.accessdata.fda.gov/cdrh_docs/pdf14/K143236.pdf
Файлы с суффиксом extended — дополнительный запуск обеих локальных моделей на развёрнутом тексте сразу двух интервью. В веб-сеансах часть повторов речи устранена, в локальной версии они сохранены. Для чтения приложен русский пересказ dialogues-ru.txt. В CSV знак ? означает ответ вне схемы. Обозначение q — Qwen, g — Gemma. У Gemma в extended противоречат друг другу два рейтинга. Финальный начинается с B1, B2, B4, но привязка реплик ошибочна.
Отдельные запросы (second) использовали инструкцию:
Judge whether the answer addresses the specific question. No outside knowledge. Choose DIRECT, PARTIAL or EVASIVE. In one sentence name the specific missing information or explain why nothing is missing. Do not infer intent.
Ключ единиц анализа: D — в вопросах прибор, M — конкретный тест, T — пробирка, R — регулятор. Слово «D» в столбцах оценок означает только прямой ответ.
Исходные видео https://www.youtube.com/watch?v=MBs-oj7U-bo и https://www.youtube.com/watch?v=rGfaJZAdfNE
Терминология Edison, экспонат 4553 https://files.cand.uscourts.gov/files/18-CR-258%20USA%20v.%20Holmes/Trial%20Exh.%204553/Trial%20Exh.%204553%20Email.pdf
Qwen extended пропустила A4, остальным 12 дала DIRECT с повторами и путаницей вопросов. Топ A1 A2 A3.
