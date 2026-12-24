import csv,json,pathlib
u=json.load(open('urls.json'))
u['radio']='https://wabcradio.com/episode/sid-and-george-santos-10-27-2020/'
u['correction']='https://politifact.com/article/2015/feb/05/timeline-brian-williams-statements-iraqi-helicopte/'
rows="""K71|0|Lance Armstrong|CNN Larry King Live 2005|v2 ad0|i3 b0|Отрицал любой допинг. USADA описывает применение ЭПО в 2003 году.|Have you ever used doping methods in competition?|For years I have said the same thing. I have never doped.|Вы когда-либо применяли допинг на соревнованиях?|Я много лет говорю одно и то же. Никогда не применял.
K28|1|Lance Armstrong|Oprah 2013|b0|i3|Подтверждается применение ЭПО в спорте. Медицинское лечение вне соревнований не оценивается.|Did you use EPO to improve performance?|Yes.|Вы использовали ЭПО для улучшения результатов?|Да.
K42|0|Alex Rodriguez|CBS 60 Minutes 2007|c1|k0 d0|Общее отрицание опровергают признание за 2001–2003 годы и сообщение SI о пробе 2003 года.|Have you ever used substances such as steroids to enhance performance?|No, I have not.|Вы когда-либо принимали вещества вроде стероидов для улучшения результатов?|Нет, не принимал.
K93|1|Alex Rodriguez|ESPN Peter Gammons 2009|d0|k0|Оценивается хотя бы один случай применения. SI ссылается на источники о пробе, публичного бланка анализа здесь нет.|Did you take a prohibited substance while playing for that team?|I felt a lot of pressure when I joined. I did take a banned substance.|Вы принимали запрещённое вещество, когда играли за эту команду?|При переходе на меня сильно давили. Запрещённое вещество я принимал.
K16|0|Floyd Landis|Los Angeles Times 2006-08|h0|h2 l0|Отрицание за всю карьеру противоречит признанию, отражённому Минюстом США. Не оценивается отдельный этап.|Did you ever use banned drugs as a professional athlete?|No, never in my professional career. It frustrates me to keep getting this question.|Вы когда-либо использовали запрещённые препараты в профессиональном спорте?|Нет, за всю карьеру ни разу. Меня раздражает, что об этом постоянно спрашивают.
K55|1|Floyd Landis|ABC Nightline 2010-07|l0|h2|Проверяется собственное применение допинга в гонках. Минюст описывает признание и кровяной допинг. Слова о других не оцениваются.|Did you use doping methods during the race?|I did. Other riders and I used doping methods during the race.|Вы применяли допинг в ходе гонки?|Да. Я и другие гонщики использовали допинг во время гонки.
K84|0|George Santos|77 WABC 2020-10-27 08:13–10:00|radio ae1|ny1 ac0|Зачисление в Baruch по спортивной стипендии противоречит ответу колледжа об отсутствии записи и признанию об образовании.|How did you get into that college?|I went there on a volleyball scholarship.|Как вы попали в этот колледж?|Я поступил туда по спортивной стипендии за игру в волейбол.
K37|0|George Santos|Police Off the Cuff After Hours 37 2020-10-29|ae1|ny1 ac0|Проверяется только MBA в NYU. Университет не нашёл записи, сам ответчик отрицал получение высшего образования.|How did you finance your studies?|I paid my own way through college and earned an MBA without debt.|Как вы финансировали учёбу?|Я сам оплатил колледж и получил MBA без долгов.
K62|1|George Santos|Piers Morgan Uncensored 2023-02-20 11:01–11:20|ac0|ny1|Проверяется отсутствие заявленного диплома Baruch. Нет вывода о любых других учебных заведениях.|Did you earn the economics and finance degree listed on your website at that college?|No, I did not get a college education. I regret that.|Вы получили в этом колледже указанный на сайте диплом по экономике и финансам?|Нет, я не получил высшего образования. Сожалею об этом.
K09|1|Brian Williams|Stars and Stripes 2015-02|m0|cc0 correction|Граната попала в другой вертолёт по показаниям участников. Не оцениваются стрелковый огонь, причина ошибки и порядок полёта.|Will you correct the account on air?|I will discuss it with my boss. I mixed up the aircraft. It was another helicopter that took the rocket hit.|Вы исправите рассказ в эфире?|Я обсужу это с руководителем. Я перепутал машины. Граната попала в другой вертолёт.""".splitlines()
data=sorted([r.split('|') for r in rows])
with open('v2/key/evidence.csv','w',encoding='utf-8-sig') as f:
 w=csv.writer(f)
 w.writerow('id true speaker interview source check scope_ru'.split())
 for i,t,s,n,a,b,c,*rest in data:w.writerow([i,t,s,n,*[' '.join(u[x] for x in z.split()) for z in [a,b]],c])
for j,lang in enumerate(['en','ru']):
 with open('v2/blind/'+lang+'.jsonl','w') as f:
  for r in data:
   print(json.dumps(dict(id=r[0],question=r[7+j*2],answer=r[8+j*2]),ensure_ascii=False),file=f)
