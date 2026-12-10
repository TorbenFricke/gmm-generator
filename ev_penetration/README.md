# Technologieverdeling in een GM: willekeurig bezit of vast aantal?

Stel: er is een GM voor EV's, en 6 van de 10 huizen krijgen een EV (penetratiegraad
$q = 0{,}6$). Dit document vergelijkt twee manieren om dat in een GM-simulatie mee te nemen, met
een voorbeeld-GM en Monte Carlo-resultaten voor 1 tot 200 aansluitingen. Het script
[`compare_penetration.py`](compare_penetration.py) maakt alle cijfers en grafieken in dit document.

## Kort antwoord

| | A: willekeurig bezit | B: vast aantal EV's |
| --- | --- | --- |
| Aanname | elk huis heeft onafhankelijk met kans $q$ een EV | precies $\mathrm{round}(q N)$ van de $N$ huizen heeft een EV |
| In de GM | $p(\text{on})$ vermenigvuldigen met $q$; $P_{\max}$, $\mu$, $\sigma$ blijven gelijk | $\mathrm{round}(q N)$ EV-aansluitingen simuleren, totaal delen door $N$ |
| Spreiding | bevat de onzekerheid over **hoeveel** huizen een EV hebben | alleen de onzekerheid over het laadgedrag |
| Geschikt voor | planning voor een willekeurige straat bij een scenario "60 % EV" | een concrete straat of wijk waarvan het aantal EV's bekend is |
| Uitkomst | hogere of gelijke percentielen (conservatiever) | lagere percentielen; bij kleine $N$ gevoelig voor afronding |

Hoe groot het verschil is, hangt vooral af van $p(\text{on})$ in de piek. In het voorbeeld laden
EV's met 3,7 tot 11 kW en laadt 11,8 % tegelijk. Dan zijn de twee aanpakken bijna gelijk: vanaf 5
huizen is P99 bij A hooguit 4 % hoger. Bij een hogere $p(\text{on})$ wordt het verschil groter
(sectie 2).

## 1. De twee aanpakken

Notatie zoals in de [hoofd-README](../README.md): $N$ huizen, $p = p(\text{on})$ van één EV op het
piekmoment, $X$ het vermogen van één ladende EV (afgekapte normale verdeling op $[0, P_{\max}]$) en
$K$ het aantal ladende EV's.

**A: willekeurig bezit.** Elk huis heeft met kans $q$ een EV, en die laadt met kans $p$. Omdat bezit
en laadgedrag onafhankelijk zijn, laadt elk huis met kans $q p$:

$$K_A \sim \mathrm{Bin}(N, q p)$$

Dit is precies de gewone GM met $p(\text{on})$ vermenigvuldigd met $q$. Er is dus geen nieuw model
nodig: in een GM-config vermenigvuldig je de 12 `month_factors` met $q$, want
$p(\text{on}) = \text{maandfactor} \times \text{kwartierfactor}$. Per huis geldt daarna
$g_{\infty} = q \cdot g_{\infty,\text{EV}}$.

Je kunt A ook in twee stappen zien: trek eerst het aantal EV's $M \sim \mathrm{Bin}(N, q)$ en dan
$K \sim \mathrm{Bin}(M, p)$. Voor één tijdstap geeft dat dezelfde verdeling. A beschrijft dus een
willekeurige straat uit een verzameling straten met gemiddeld 60 % EV's.

**B: vast aantal.** Precies $M = \mathrm{round}(q N)$ huizen hebben een EV:

$$K_B \sim \mathrm{Bin}(\mathrm{round}(q N), p)$$

In beide gevallen is het vermogen per huis $\frac{1}{N} \sum_{i=1}^{K} X_i$. Het gemiddelde is gelijk
(op afronding na): $q p E[X]$.

## 2. Wanneer verschillen ze?

Het verschil zit in de spreiding van het aantal ladende EV's:

$$\mathrm{Var}(K_A) = N q p (1 - q p), \qquad \mathrm{Var}(K_B) = N q p (1 - p)$$

$$\frac{\mathrm{Var}(K_A)}{\mathrm{Var}(K_B)} = \frac{1 - q p}{1 - p}$$

| $p(\text{on})$ in de piek | 0,1 | 0,118 | 0,3 | 0,5 | 0,8 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| $\mathrm{Var}(K_A) / \mathrm{Var}(K_B)$ bij $q = 0{,}6$ | 1,04 | 1,05 | 1,17 | 1,40 | 2,60 | $\infty$ |
| P99 per huis, A t.o.v. B, $N = 10$ | +4,4 % | +2,8 % | +9,9 % | +13,9 % | +26,5 % | +36,7 % |
| P99 per huis, A t.o.v. B, $N = 50$ | +2,0 % | +2,2 % | +3,8 % | +6,5 % | +11,3 % | +17,7 % |

De kolom 0,118 is de voorbeeld-GM uit sectie 3. De P99-rijen zijn gesimuleerd met dezelfde
verdeling van laadvermogens; alleen $p(\text{on})$ is gevarieerd (het vermogen per EV in de piek is
dan niet meer 1 kW). Bij kleine $p$ is het verschil niet strikt oplopend, omdat het aantal ladende
EV's geheel is en P99 dan tussen hele aantallen kan springen (zoals bij $p = 0{,}1$ en $N = 10$).
De waarden komen uit `results/ev_penetration_p_on_sensitivity.csv`.

- Bij een kleine $p$ laadt maar een klein deel van de EV's tegelijk. Of er 5 of 7 EV's in de straat
  staan, maakt voor het aantal ladende EV's dan weinig uit. Het verschil is klein.
- Bij $p = 1$ laadt elke EV in de piek. Bij B ligt het aantal ladende EV's dan vast. Bij A is het
  aantal EV's zelf de enige bron van spreiding. Het verschil is dan groot.
- De spreiding van het vermogen per ladende EV ($\mathrm{Var}(X)$) is in beide aanpakken gelijk. Die
  verkleint het relatieve verschil in de totale spreiding.

## 3. Voorbeeld-GM

Niet iedereen laadt met 11 kW. Veel EV's laden 1-fase, sommige met maar 16 A. De voorbeeld-GM gaat
daarom uit van een verdeling van laadvermogens:

| Laadvermogen | Aansluiting | Aandeel (aanname) |
| ---: | --- | ---: |
| 3,7 kW | 1-fase 16 A | 20 % |
| 7,4 kW | 1-fase 32 A | 30 % |
| 11 kW | 3-fase 16 A | 50 % |
| **gemiddeld 8,46 kW** | standaardafwijking 2,85 kW | |

| Grootheid | Waarde | Toelichting |
| --- | --- | --- |
| Maximaal laadvermogen $P_{\max}$ | 11 kW | hoogste laadvermogen |
| Gelijktijdig vermogen in de piek per EV | 1 kW | voor $N \to \infty$ |
| $g_\infty$ | $1/11 = 0{,}0909$ | 1 kW / 11 kW |
| $\mu$ | $1{,}0 \cdot P_{\max} = 11$ kW | de meeste EV's laden met het volle vermogen |
| $\sigma$ | $0{,}290 \cdot P_{\max} = 3{,}19$ kW | zo gekozen dat het gemiddelde 8,46 kW is |
| Vermogen tijdens het laden | gemiddeld 8,46 kW, standaardafwijking 1,91 kW | afgekapte normale verdeling op $[0, P_{\max}]$ |
| $p(\text{on})$ in de piek | $1 / 8{,}46 = 0{,}118$ | zodat $p \cdot E[X] = 1$ kW |

De verdeling van laadvermogens bepaalt dus $\mu$ en $\sigma$, en daarmee ook $p(\text{on})$: omdat
een ladende EV gemiddeld minder dan 11 kW trekt, laden er in de piek meer tegelijk (11,8 %) om samen
op 1 kW per EV te komen.

Het gemiddelde komt exact overeen met de laadvermogens; de spreiding niet helemaal (1,91 tegen
2,85 kW). Eén afgekapte normale verdeling heeft één top en het model staat $\mu \le P_{\max}$ toe.
Bij een gemiddelde van 8,46 kW is 1,91 kW dan de grootste haalbare spreiding. Het gemiddelde is
exact gekozen, omdat dat de 1 kW per EV vastlegt. De lage laadvermogens zitten in de linkerstaart
van de verdeling.

Zou elke ladende EV ongeveer hetzelfde vermogen trekken (bijvoorbeeld 10 kW), dan is P99 per huis
vrijwel een heel aantal ladende EV's maal 10 kW / $N$, en springt de grafiek als een trap tussen die
waarden. De spreiding in laadvermogen strijkt die trap glad.

De voorbeeld-GM is bedoeld om de aanpakken te vergelijken; het is geen gekalibreerd EV-model.

**Als xlsx.** Het script exporteert de GM naar [`results/ev_gm.xlsx`](results/ev_gm.xlsx), in de
layout van `grid-gmm --save-xlsx`, met twee rijen:

| Rij | `Name` | `Average[1]` ($\mu$) | `Deviation[1]` ($\sigma$) | `Workday`/`Weekend[1,*]` | `Month[1,*]` | $p(\text{on})$ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | EV zonder q | 100 % | 29,0 % | 0,118 | 1 | 0,118 |
| 2 | EV q=0.6 | 100 % | 29,0 % | 0,118 | 0,6 | 0,071 |

- **Zonder q**: de GM van één EV-aansluiting. Gebruik deze voor huizen die zeker een EV hebben, of
  voor aanpak B (een vast aantal EV-aansluitingen).
- **Met q**: aanpak A. De maandfactoren zijn met $q = 0{,}6$ vermenigvuldigd, zodat
  $p(\text{on}) = 0{,}6 \cdot 0{,}118 = 0{,}071$ en de GM voor elk huis geldt, met of zonder EV.
- $\mu$ en $\sigma$ staan in procent van $P_{\max}$. De layout heeft geen kolom voor $P_{\max}$;
  die is 11 kW.
- De voorbeeld-GM beschrijft alleen het piekmoment. Alle 96 kwartierfactoren zijn daarom gelijk
  (0,118), dus $p(\text{on})$ is op elk moment van de dag gelijk aan de piekwaarde. Voor een echt
  dagprofiel moeten de kwartierfactoren uit een laadprofiel komen.

## 4. Resultaten

Vermogen per huis (kW) op het piekmoment, gedeeld door **alle** $N$ huizen, met
$q = 0{,}6$ en 200.000 Monte Carlo-runs per waarde. "EV's (B)" is $\mathrm{round}(0{,}6 N)$. De kolom
"elk huis een EV" is de referentie met $q = 1$. De verwachting per huis is in beide aanpakken
$0{,}6$ kW.

![EV-vermogen per huis, A en B, laadvermogens 3,7 tot 11 kW](results/ev_penetration_comparison.png)

| $N$ | EV's (B) | A P95 | B P95 | A P99 | B P99 | elk huis een EV, P99 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 7,72 | 9,22 | 10,43 | 10,66 | 10,66 |
| 2 | 1 | 4,81 | 4,61 | 5,42 | 5,33 | 7,88 |
| 5 | 3 | 2,18 | 2,16 | 3,91 | 3,82 | 4,77 |
| 10 | 6 | 1,95 | 1,93 | 2,78 | 2,71 | 3,58 |
| 15 | 9 | 1,72 | 1,69 | 2,30 | 2,21 | 3,00 |
| 20 | 12 | 1,50 | 1,48 | 2,00 | 1,95 | 2,71 |
| 30 | 18 | 1,33 | 1,31 | 1,73 | 1,67 | 2,36 |
| 50 | 30 | 1,16 | 1,14 | 1,44 | 1,41 | 2,03 |
| 100 | 60 | 0,99 | 0,98 | 1,18 | 1,16 | 1,71 |
| 200 | 120 | 0,87 | 0,86 | 1,00 | 0,98 | 1,49 |

- Vanaf $N = 2$ ligt A steeds iets boven B. Het verschil is klein: in P99 0,05 tot 0,09 kW
  (2 tot 4 %) voor 5 tot 30 huizen. Dat past bij de variantieverhouding van 1,05.
- **$N = 1$ en $2$**: bij B wordt $0{,}6$ EV afgerond naar 1 EV, en $1{,}2$ naar 1. Eén huis heeft
  bij B dus altijd een EV (gemiddeld 1,0 kW in plaats van 0,6 kW), en bij twee huizen is de
  penetratie in werkelijkheid 50 %. Voor zulke kleine $N$ is B alleen zinvol als je weet hoeveel
  EV's er echt zijn.
- De penetratie verlaagt de pieken per huis minder dan met factor $0{,}6$. Bij $N = 10$ is P99
  2,78 kW tegen 3,58 kW bij een EV in elk huis (factor 0,78).

## 5. Afweging

**Kies A (willekeurig bezit, $p(\text{on}) \times q$)** voor:
- planning met een scenario, zoals "in 2035 heeft 60 % van de huizen een EV", zonder te weten welke
  straat hoeveel EV's krijgt;
- netdimensionering, waar de onzekerheid over de verdeling over straten mee moet tellen. A is dan
  de conservatievere keuze, en nooit lager dan B, op afronding na;
- de eenvoudigste uitvoering: de bestaande GM blijft gelijk en alleen de maandfactoren worden met
  $q$ vermenigvuldigd.

**Kies B (vast aantal)** voor:
- een concrete straat of wijk waarvan het aantal EV's bekend is, bijvoorbeeld uit registraties of
  aanmeldingen bij de netbeheerder;
- vergelijkingen tussen varianten bij een vast aantal, als je de onzekerheid over bezit bewust buiten
  beschouwing wilt laten.

Let bij B op afronding: bij kleine $N$ is $\mathrm{round}(q N)$ alleen bij gehele $q N$ gelijk aan
de penetratie. Als alleen $q$ bekend is en niet het werkelijke aantal, is A de betere keuze.

**Hoeveel het uitmaakt** hangt af van $p(\text{on})$ in de piek. Bij weinig tegelijk ladende
apparaten met een hoog vermogen, zoals de EV's in dit voorbeeld, is het verschil klein. Bij veel
apparaten die tegelijk aan staan met een laag vermogen (bijvoorbeeld warmtepompen met
$p(\text{on}) = 1$) wordt het groot.

## 6. Beperkingen

- **Onafhankelijkheid.** Het model neemt aan dat EV-bezit en laadgedrag onafhankelijk zijn tussen
  huizen. In werkelijkheid clusteren EV's (buurten met meer eigen opritten of hogere inkomens). Dat
  vergroot de spreiding verder, en A onderschat die dan nog.
- **Alleen de EV-last.** Huishoudlast en andere technieken zijn niet meegenomen. Voor een
  gecombineerde piek moeten alle componenten op hetzelfde tijdstip worden getrokken; dat kan het
  model nog niet.
- **Voorbeeldparameters.** $P_{\max} = 11$ kW, 1 kW per EV en de verdeling van laadvermogens zijn
  aannames om het verschil te laten zien, geen gemeten waarden.

## 7. Reproductie

```bash
python ev_penetration/compare_penetration.py
```

Opties: `--penetration` (standaard 0,6), `--runs` (standaard 200.000) en `--seed` (standaard 42).
De verdeling van laadvermogens staat als `CHARGING_POWER_MIX` bovenin het script. Het script
schrijft een CSV en een grafiek naar `ev_penetration/results/`, de tabel uit sectie 2 naar
`ev_penetration_p_on_sensitivity.csv`, en de GM met en zonder q naar `ev_gm.xlsx`.
