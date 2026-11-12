# Jak czytać wyniki analizy DBSCAN — instrukcja do CSV i PNG

Ten plik opisuje dwa wyniki analizy wrażliwości DBSCAN:

- **`overall_parameter_metrics.csv`** — tabela ze statystykami dla każdej kombinacji parametrów.
- **`parameter_grid_overview.png`** — sześć kolorowych map pokazujących najważniejsze statystyki z CSV.

**Co badamy?** Czy zmiana ustawień DBSCAN wpływa na liczbę obszarów AOI wykrywanych na podstawie **centrów fiksacji I-DT**. To analiza skupisk spojrzeń, **nie** sprawdzian tego, czy algorytm poprawnie rozpoznał cyfry lub litery.

## 1. Jakie dane zostały przeanalizowane?

- **36 uczestników**, **3456 prób (triali)**, **48 797 fiksacji I-DT**.
- Każdy trial każdego uczestnika jest analizowany **osobno**.
- Dla każdego triala sprawdzono 12 ustawień (3 wartości `eps` × 4 wartości `min_samples`):

  | `min_samples` ↓ / `eps` → | 15 px | 20 px | 25 px |
  |---|---:|---:|---:|
  | **2** | ✓ | ✓ | ✓ |
  | **3** | ✓ | ✓ | ✓ |
  | **4** | ✓ | ✓ | ✓ |
  | **5** | ✓ | ✓ | ✓ |

Co oznaczają parametry?

- **`eps`** to maksymalna odległość (w pikselach) przy szukaniu sąsiednich centrów fiksacji. Większe `eps` łatwiej łączy punkty, a nawet odległe części napisu mogą zostać połączone łańcuchem sąsiednich fiksacji.
- **`min_samples`** to minimalna liczba fiksacji w takim sąsiedztwie, **łącznie z badaną fiksacją**, potrzebna do utworzenia punktu rdzeniowego klastra. Większe `min_samples` utrudnia utworzenie klastra.
- **AOI** w tych wynikach oznacza wykryty **klaster centrów fiksacji**. Nie jest automatycznie przypisany do jednej cyfry ani jednego znaku tekstu.
- **Szum (`noise`)** to poprawna fiksacja, której DBSCAN nie przypisał do żadnego klastra.

## 2. Jak czytać obraz `parameter_grid_overview.png`?

![Sześć map porównujących parametry DBSCAN](parameter_grid_overview.png)

W **każdej** z sześciu map:

- **Poziomo (`eps`)**: 15, 20 lub 25 pikseli.
- **Pionowo (`min_samples`)**: 2, 3, 4 lub 5.
- **Jedno pole**: wyniki jednej kombinacji parametrów **dla całego zbioru**.
- **Liczba w polu**: wartość statystyki; najprościej odczytać właśnie tę liczbę.
- **Kolor**: pomaga znaleźć małe i duże wartości **w obrębie danej mapy**. Nie porównuj kolorów pomiędzy różnymi mapami — używają różnych skal i palet.
- **`N/A`**: wskaźnik nie jest liczony dla pierwszej wartości parametru, bo brakuje wcześniejszej konfiguracji do porównania.

### Mapa 1 (górna lewa) — `Median AOIs per trial`

**Mediana liczby AOI w jednym trialu.** Mediana to środkowa wartość po ustawieniu wyników triali w kolejności rosnącej.

- Np. **2.0** dla `eps=20`, `min_samples=2` oznacza, że środkowa liczba wykrytych AOI wynosi **2 na trial**.
- **0.0** oznacza, że w co najmniej połowie triali nie znaleziono żadnego AOI (w tych danych). Nie jest to „idealnie mało obszarów”.
- Więcej AOI nie oznacza automatycznie lepszej jakości: można podzielić jeden obszar na zbyt wiele małych skupisk.

### Mapa 2 (górna środkowa) — `Mean participant noise [%]`

**Średni procent fiksacji odrzuconych jako szum, liczony z równą wagą każdego uczestnika.** Najpierw skrypt oblicza udział szumu dla danej osoby, a potem uśrednia go dla 36 osób.

- Np. **11,1%** dla `eps=20`, `min_samples=2` oznacza, że średnio około 11 na 100 poprawnych fiksacji nie dostało etykiety AOI.
- Zwykle **mniejsza wartość** jest korzystniejsza, ale **0%** nie dowodzi dobrej jakości: duże `eps` może połączyć cały napis w jeden klaster.
- W CSV istnieje również **`WEIGHTED_NOISE_PERCENT`** (tu **10,6%**): w tej odmianie liczymy łącznie wszystkie szumowe fiksacje i dzielimy przez wszystkie poprawne fiksacje. To inna statystyka niż średnia dla uczestników.

### Mapa 3 (górna prawa) — `Median largest-cluster share [%]`

**Mediana procentu poprawnych fiksacji należących do największego klastra w trialu.** Najpierw liczymy udział największego klastra w każdym trialu, a potem medianę między trialami.

- Np. **50,0%** dla `eps=20`, `min_samples=2`: środkowy udział największego AOI wynosi 50% wszystkich poprawnych fiksacji w danym trialu.
- Wartość bliska **100%** sugeruje, że jeden AOI przejął prawie wszystkie fiksacje, być może łącząc kilka różnych obszarów.
- **Uwaga: 0% może oznaczać brak jakiegokolwiek wykrytego AOI**, a nie idealny podział. Dlatego tę mapę trzeba czytać razem z liczbą AOI i udziałem szumu.

### Mapa 4 (dolna lewa) — `Trials with exactly 1 AOI [%]`

**Procent triali, w których znaleziono dokładnie jeden klaster AOI** (nie zero i nie dwa).

- Np. **28,1%** dla `eps=20`, `min_samples=2`: mniej więcej 28 na 100 triali zakończyło się **jednym** wykrytym AOI.
- Wysoki procent może oznaczać, że DBSCAN łączy wiele miejsc patrzenia w jeden obszar.
- Niski procent **nie jest automatycznie dobry**, bo może wynikać z tego, że wiele triali ma **zero** AOI. Aby to sprawdzić, zajrzyj do kolumny `NO_AOI_TRIAL_PERCENT` w CSV.

### Mapa 5 (dolna środkowa) — `Median ARI vs previous eps`

**Mediana zgodności podziału fiksacji z poprzednią wartością `eps`**, przy takim samym `min_samples`.

- Np. `eps=20` jest porównywane z **15**, a `eps=25` z **20**.
- **ARI** (*Adjusted Rand Index*) mierzy podobieństwo przypisania tych samych punktów do klastrów; nazwy i numery klastrów nie mają znaczenia. W obliczeniu uwzględniane są także punkty oznaczone jako szum.
- **1,00** to identyczny podział; wartość bliska **0** oznacza zgodność zbliżoną do losowej. ARI może być też ujemny.
- Np. **0,73** dla `eps=20`, `min_samples=2` wskazuje umiarkowanie wysokie podobieństwo do wyniku z `eps=15`, `min_samples=2`.
- Przy `eps=15` widać **`N/A`**, bo nie ma poprzedniego `eps` z testowanego zakresu.
- **Pułapka:** `ARI=1` może pojawić się także wtedy, gdy obie konfiguracje przypisują wszystkie fiksacje do jednego klastra lub wszystkie do szumu. Wysoka zgodność nie dowodzi, że AOI są właściwe.

### Mapa 6 (dolna prawa) — `Median ARI vs previous min_samples`

**Mediana zgodności podziału z poprzednią wartością `min_samples`**, przy tym samym `eps`.

- `min_samples=3` jest porównywane z **2**, `4` z **3**, a `5` z **4**.
- Interpretacja ARI jest taka sama jak na mapie 5.
- Przy `min_samples=2` widać **`N/A`**, bo to najmniejsza badana wartość.
- **ARI bliski 1** oznacza niewielką zmianę etykiet między sąsiednimi ustawieniami, **nie** potwierdzenie poprawności wykrytych obszarów.

## 3. Przykład: jak odczytać jedną konfigurację?

Znajdź w każdym z sześciu paneli pole **`eps=20` / `min_samples=2`** (środkowa kolumna, pierwszy wiersz):

| Statystyka | Wynik | Proste znaczenie |
|---|---:|---|
| Mediana AOI na trial | **2,0** | Typowy trial ma około 2 wykryte skupiska |
| Średni szum uczestników | **11,1%** | Około 11% fiksacji nie otrzymuje AOI, średnio po uczestnikach |
| Mediana udziału największego klastra | **50,0%** | Największy klaster obejmuje typowo połowę poprawnych fiksacji triala |
| Triale z dokładnie jednym AOI | **28,1%** | Około 28 na 100 triali ma jeden wykryty AOI |
| ARI względem `eps=15` | **0,73** | Podział wykazuje pewne podobieństwo do sąsiedniej konfiguracji |
| ARI względem poprzedniego `min_samples` | **N/A** | Brak wartości mniejszej niż 2 w tym teście |

Z pliku CSV dla tej samej konfiguracji można dodatkowo odczytać: **średnio 2,76 AOI na trial**, **10,6% szumu ważonego liczbą fiksacji** i **2,17% triali bez żadnego AOI**. Średnia i mediana liczby AOI to **różne** miary: średnia reaguje mocniej na triale z wyjątkowo wieloma klastrami.

**Wniosek:** jest to sensowna konfiguracja **do dalszej weryfikacji**, ale nie możemy na podstawie tego wykresu powiedzieć, że jest najlepsza lub że klastry odpowiadają pojedynczym znakom tekstu.

## 4. Co znaczą kolumny `overall_parameter_metrics.csv`?

**Jeden wiersz** w tabeli = **jedna konfiguracja `EPS_PX` + `MIN_SAMPLES`**. Zestawienie ma 12 wierszy danych.

| Nazwa kolumny | Znaczenie prostymi słowami |
|---|---|
| `EPS_PX` | Maksymalna odległość sąsiedztwa DBSCAN w pikselach |
| `MIN_SAMPLES` | Minimalna liczba pobliskich fiksacji potrzebna do punktu rdzeniowego |
| `N_PARTICIPANTS` | Liczba uczestników objętych analizą |
| `N_TRIALS` | Liczba analizowanych prób |
| `N_FIXATIONS` | Łączna liczba wierszy z fiksacjami I-DT |
| `N_VALID_FIXATIONS` | Liczba fiksacji z poprawnymi współrzędnymi, które mogą być klastrowane |
| `N_NOISE_FIXATIONS` | Ile poprawnych fiksacji DBSCAN zaklasyfikował jako szum |
| `TOTAL_AOIS` | Suma wykrytych klastrów ze wszystkich triali; identyfikatory AOI zaczynają się od nowa w każdym trialu |
| `MEAN_AOIS_PER_TRIAL` | Średnia liczba AOI na trial, także z trialami mającymi zero AOI |
| `MEDIAN_AOIS_PER_TRIAL` | Mediana liczby AOI na trial (mapa 1) |
| `WEIGHTED_NOISE_PERCENT` | Procent szumu liczony **łącznie ze wszystkich poprawnych fiksacji** |
| `MEAN_PARTICIPANT_NOISE_PERCENT` | Średni procent szumu **u uczestników**, z równą wagą każdej osoby (mapa 2) |
| `MEDIAN_LARGEST_CLUSTER_PERCENT` | Mediana procentu fiksacji zajętych przez największy klaster w trialu; dla triala bez klastrów skrypt zapisuje 0% (mapa 3) |
| `MEAN_PARTICIPANT_MEDIAN_LARGEST_CLUSTER_PERCENT` | Średnia z median udziału największego klastra policzonych osobno dla poszczególnych osób |
| `SINGLE_AOI_TRIAL_PERCENT` | Procent triali z **dokładnie 1 AOI** (mapa 4) |
| `NO_AOI_TRIAL_PERCENT` | Procent triali z **0 AOI** |
| `MEDIAN_ARI_VS_PREVIOUS_EPS` | Mediana ARI porównującego podziały z poprzednim `eps` przy stałym `min_samples` (mapa 5) |
| `MEDIAN_ARI_VS_PREVIOUS_MIN_SAMPLES` | Mediana ARI porównującego podziały z poprzednim `min_samples` przy stałym `eps` (mapa 6) |

**Różnica między miarami:**

- **Średnia (`MEAN`)** — sumujemy wartości i dzielimy przez ich liczbę; nietypowo wysokie wartości mocno na nią wpływają.
- **Mediana (`MEDIAN`)** — wartość środkowa; mniej wrażliwa na pojedyncze nietypowe triale.
- **Ważony szum (`WEIGHTED_NOISE_PERCENT`)** — uczestnik z większą liczbą poprawnych fiksacji ma większy wpływ na wynik.
- **Średni szum uczestników (`MEAN_PARTICIPANT_NOISE_PERCENT`)** — każdy uczestnik ma taką samą wagę, niezależnie od liczby fiksacji.

## 5. Jak oceniać wyniki bez błędnych wniosków?

Patrz **jednocześnie** na trzy sprawy:

1. **Szum:** czy algorytm odrzuca bardzo dużo fiksacji?
2. **Liczbę AOI i dominację największego klastra:** czy prawie wszystko zlewa w jeden AOI albo tworzy bardzo wiele małych AOI?
3. **Stabilność ARI:** czy niewielka zmiana parametrów całkowicie zmienia przypisania fiksacji?

W Twoim zbiorze `min_samples=4` i `5` często powodują, że w trialu nie ma żadnego AOI. Natomiast przy dużym `eps` i małym `min_samples` rośnie ryzyko połączenia całego napisu w jeden klaster. Parametry `eps=20`, `min_samples=2` oraz `eps=25`, `min_samples=2` warto zachować jako **kandydatów do porównania**, obok wcześniejszego wariantu `eps=25`, `min_samples=3`.

**Ostateczna ocena AOI wymaga dodatkowej walidacji**, np. względem geometrycznych obszarów poszczególnych znaków. Same wykresy nie rozstrzygają, czy dany klaster odpowiada rzeczywistemu obszarowi zainteresowania.

## 6. Ważne ograniczenia

- To analiza **przestrzennych centrów fiksacji I-DT**, a nie surowych próbek gaze. Każda fiksacja stanowi jeden punkt, niezależnie od czasu jej trwania.
- **DBSCAN nie widzi tekstu.** Odtworzenie czcionki i przesunięcie napisu (`offset-x`, `offset-y`) służą wizualizacji pojedynczych triali i **nie zmieniają** wyników tej tabeli ani map.
- **Prostokąty klastrów nie są granicami pojedynczych liter lub cyfr.**
- W tym przebiegu `N_VALID_FIXATIONS` jest równe `N_FIXATIONS` (48 797). Gdyby w innych danych były niepoprawne współrzędne, procent szumu liczony jest tylko względem poprawnych fiksacji.
- Przy `min_samples=2` nawet para bliskich fiksacji może utworzyć klaster; nie musi on być znaczącym AOI w sensie eksperymentalnym.

---

**Pliki źródłowe:** `overall_parameter_metrics.csv`, `parameter_grid_overview.png`. Opis definicji metryk odpowiada obliczeniom w `tests/aoi_parameter_grid.py` z obecnej struktury projektu.
