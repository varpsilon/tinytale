# TinyTale

a ~129M-parameter byte-level BPE GPT trained from scratch on english fairy tales, folk tales, fantasy, children's stories, adventure and school novels. 284 public-domain Gutenberg books, 7,133 stories, 24,063,295 words, 130,833,210 characters. 8,192-token BPE vocabulary. no pretrained weights; just pytorch and a short pipeline.

the original 56-book, 26.16M-char corpus is preserved verbatim as the first 56 books and expanded 5.000x with 228 additional curated, cleaned and deduplicated Gutenberg books.

current state:

| | |
|---|---:|
| corpus | 130,833,210 chars / 24,063,295 words / 7,133 stories |
| books | 284 (105 collections + 179 novels, english only) |
| expansion vs original 56-book base | 5.000x (26,164,071 -> 130,833,210 chars) |
| candidate books | 461 processed / 461 accepted (170,247,362 chars) -> 228 selected new books |
| train / val chars | 117,763,620 / 13,167,746 (89.9 / 10.1) |
| train / val stories | 6,510 / 623 documents (whole stories or whole chapters) |
| split | whole-story ~10% per book for collections; contiguous end-of-book chapter suffix nearest 10% for the 179 novels |
| tokenizer | 8,192-token byte-level BPE (incl. `<|endoftext|>`), 0 OOV |
| train / val tokens | 30,289,569 / 3,383,361 (0.257 tokens/char, ~3.89 chars/token) |
| model | 128,987,392 params, 24 layers, 640 dim, 10 heads, 512 context |
| training | 50,000 steps, 8 x 512 = 4,096 tokens/step, 204.8M tokens (~6.8 epochs), AdamW + warmup/cosine |
| checkpoints | `checkpoints_bpe/model.pt` (~1.6 GB resume state), `checkpoints_bpe/best.pt` (~0.5 GB best val) |

## corpus

284 english-language public-domain books from Project Gutenberg: the original 56-book collection (classic fairy/folk collections, the Lang coloured fairy books, fantasy, children's and school stories, plus 20 classic novels) and 228 new books chosen from 461 curated Gutenberg candidates (`data/expansion/books.json`). the expansion adds more fairy/folk/myth collections, children's fiction, school stories, adventure novels and animal stories while rejecting poetry, plays, non-fiction, picture books and heavy dialect. every candidate is pinned by Gutenberg id and sha256 in `data/expansion/fetch_manifest.json`.

the original 56-book snapshot in `data/expansion/base/` is preserved byte-for-byte: the expanded `combined.txt` starts with the exact base text and keeps every base story offset intact. per-book stats are in `data/processed/manifest.json` and `data/processed/split_manifest.json`; the expansion report is `data/expansion/corpus_report.json` and the exact selected ids are in `data/expansion/selection.json`.

selection is deterministic: 461/461 candidates pass cleaning/quality gates; story-level exact + bottom-k 5-gram shingle dedup removes duplicates against the base corpus and each other; author/group diversity caps prevent any one author/group dominating; the final ranked selection takes 228 books to hit the 5x target. 27 ranked candidates were skipped by the group cap; 7 duplicate stories (~70.7k chars) were dropped from 3 selected books.

| group | books | stories | chars | words |
|---|---:|---:|---:|---:|
| collections | 105 | 2,880 | 43,752,769 | 8,163,919 |
| novels | 179 | 4,253 | 87,071,034 | 15,899,376 |
| **total (story spans)** | **284** | **7,133** | **130,823,803** | **24,063,295** |

the full file is 130,833,210 chars; the extra 9,407 chars are book-title headers between story spans.

<details>
<summary>all 284 books</summary>

| book | kind | stories | chars | words |
|---|---|---:|---:|---:|
| Aesop's Fables | collection | 284 | 191,627 | 37,282 |
| English Fairy Tales | collection | 43 | 264,513 | 51,131 |
| The Fairy Book | collection | 36 | 654,134 | 120,161 |
| Celtic Fairy Tales | collection | 26 | 310,925 | 60,769 |
| More English Fairy Tales | collection | 49 | 248,888 | 48,677 |
| Household Tales (Grimm) | collection | 211 | 1,469,704 | 283,136 |
| Andersen's Fairy Tales | collection | 126 | 1,989,767 | 370,568 |
| The Blue Fairy Book | collection | 37 | 726,995 | 138,091 |
| The Red Fairy Book | collection | 37 | 647,863 | 124,192 |
| The Green Fairy Book | collection | 42 | 617,825 | 115,703 |
| The Yellow Fairy Book | collection | 48 | 576,015 | 109,855 |
| The Grey Fairy Book | collection | 35 | 509,601 | 96,928 |
| The Violet Fairy Book | collection | 35 | 526,735 | 101,722 |
| The Crimson Fairy Book | collection | 36 | 502,232 | 97,113 |
| The Brown Fairy Book | collection | 32 | 502,758 | 96,598 |
| The Pink Fairy Book | collection | 41 | 505,157 | 97,682 |
| The Orange Fairy Book | collection | 33 | 509,468 | 97,804 |
| The Olive Fairy Book | collection | 28 | 479,164 | 90,599 |
| The Lilac Fairy Book | collection | 33 | 506,372 | 97,786 |
| The Arabian Nights Entertainments | collection | 32 | 589,051 | 110,510 |
| Indian Fairy Tales | collection | 28 | 303,341 | 57,642 |
| Tales of the Punjab | collection | 43 | 370,905 | 68,446 |
| The Scottish Fairy Book | collection | 28 | 339,975 | 64,805 |
| Fairy and Folk Tales of the Irish Peasantry | collection | 64 | 556,638 | 104,214 |
| Irish Fairy Tales (Stephens) | collection | 10 | 350,594 | 66,019 |
| Japanese Fairy Tales (Ozaki) | collection | 21 | 368,700 | 70,083 |
| Japanese Fairy Tales (Grace James) | collection | 38 | 340,995 | 64,475 |
| The Mabinogion | collection | 12 | 553,460 | 104,725 |
| Edmund Dulac's Fairy-Book | collection | 15 | 308,490 | 57,728 |
| Fairy Tales of All Nations | collection | 28 | 429,809 | 77,684 |
| The Tales of Mother Goose | collection | 8 | 90,405 | 16,972 |
| The Happy Prince and Other Tales | collection | 5 | 85,528 | 16,162 |
| The Great Big Treasury of Beatrix Potter | collection | 19 | 155,068 | 27,960 |
| The Junior Classics, Volume 1 | collection | 115 | 689,378 | 131,371 |
| The Junior Classics, Volume 4 | collection | 79 | 706,670 | 133,941 |
| The Junior Classics, Volume 5 | collection | 38 | 733,282 | 136,522 |
| Alice's Adventures in Wonderland | novel | 12 | 142,535 | 26,322 |
| Through the Looking-Glass | novel | 12 | 158,655 | 29,085 |
| Anne of Green Gables | novel | 38 | 558,128 | 102,225 |
| Black Beauty | novel | 49 | 301,667 | 59,685 |
| Gulliver's Travels | novel | 39 | 569,165 | 102,905 |
| The Jungle Book | novel | 7 | 270,803 | 50,762 |
| The Second Jungle Book | novel | 8 | 343,643 | 63,566 |
| Lilith | novel | 47 | 497,946 | 93,436 |
| Little Women | novel | 47 | 1,004,595 | 185,867 |
| Peter Pan | novel | 17 | 254,448 | 47,107 |
| Phantastes | novel | 25 | 369,697 | 68,595 |
| The Princess and Curdie | novel | 35 | 297,907 | 55,836 |
| The Princess and the Goblin | novel | 32 | 272,486 | 50,804 |
| Robinson Crusoe | novel | 20 | 620,344 | 120,800 |
| The Secret Garden | novel | 27 | 427,431 | 80,465 |
| Treasure Island | novel | 34 | 359,918 | 67,867 |
| The Water-Babies | novel | 8 | 351,940 | 66,495 |
| The Wind in the Willows | novel | 12 | 323,700 | 58,343 |
| Winnie-the-Pooh | novel | 10 | 120,222 | 22,059 |
| The Wonderful Wizard of Oz | novel | 24 | 205,379 | 39,272 |
| Winning His Spurs: A Tale of the Crusades | novel | 26 | 528,018 | 96,050 |
| Aunt Jo's scrap-bag, Volume 4 | collection | 12 | 244,844 | 45,475 |
| Unknown to History: A Story of the Captivity of Mary of Scotland | novel | 45 | 923,763 | 166,875 |
| The Story of the Grail and the Passing of Arthur | novel | 23 | 478,976 | 91,744 |
| Heidi | novel | 23 | 487,005 | 91,261 |
| The White Company | novel | 38 | 808,142 | 150,387 |
| Jack Archer: A Tale of the Crimea | novel | 25 | 533,776 | 96,192 |
| Her Father's Daughter | novel | 33 | 707,472 | 130,754 |
| Allan Quatermain | novel | 26 | 560,239 | 103,501 |
| Erling the Bold | novel | 25 | 541,384 | 99,052 |
| Snowflakes and Sunbeams; Or, The Young Fur-traders: A Tale of the Far North | novel | 31 | 677,795 | 120,793 |
| King Solomon's Mines | novel | 20 | 438,030 | 81,250 |
| "Us," An Old Fashioned Story | novel | 12 | 266,236 | 49,432 |
| Aunt Jo's scrap-bag, Volume 3 | collection | 10 | 223,175 | 41,247 |
| Fairy tales from far and near | collection | 12 | 269,723 | 52,471 |
| Jack and Jill | novel | 22 | 495,982 | 92,756 |
| The Puritan Twins | novel | 6 | 135,268 | 25,104 |
| The Children of the New Forest | novel | 27 | 609,089 | 113,776 |
| Wet Magic | novel | 12 | 270,733 | 48,871 |
| The Boys and I: A Child's Story for Children | novel | 12 | 270,926 | 51,756 |
| Eyebright: A Story | novel | 12 | 272,102 | 50,076 |
| The Prince and the Page: A Story of the Last Crusade | novel | 16 | 364,032 | 65,391 |
| The Story of the Champions of the Round Table | novel | 28 | 639,074 | 120,174 |
| Ivanhoe: A Romance | novel | 44 | 1,005,662 | 174,857 |
| Countess Kate | novel | 15 | 343,497 | 63,506 |
| Rose in Bloom A Sequel to "Eight Cousins" | novel | 22 | 504,532 | 94,097 |
| A little Swiss boy | novel | 11 | 253,897 | 47,699 |
| The Railway Children | novel | 14 | 324,280 | 59,173 |
| The Pioneers; Or, The Sources of the Susquehanna | novel | 41 | 952,965 | 169,844 |
| The Lion of the North: A Tale of the Times of Gustavus Adolphus | novel | 25 | 584,906 | 104,744 |
| The Story of King Arthur and his Knights | novel | 25 | 586,008 | 109,321 |
| The Count of Monte Cristo | novel | 111 | 2,603,565 | 457,654 |
| The Settlers: A Tale of Virginia | novel | 14 | 330,342 | 59,460 |
| Just Patty | novel | 12 | 284,705 | 48,951 |
| The Story of Sir Launcelot and His Companions | novel | 28 | 664,945 | 126,735 |
| The Spy | novel | 35 | 831,715 | 144,787 |
| In the Eastern Seas | novel | 37 | 879,470 | 162,572 |
| The Dove in the Eagle's Nest | novel | 25 | 597,341 | 106,532 |
| In Freedom's Cause : A Story of Wallace and Bruce | novel | 27 | 648,912 | 117,575 |
| A Little Country Girl | novel | 11 | 264,537 | 48,074 |
| The Tapestry Room: A Child's Romance | novel | 11 | 267,219 | 49,175 |
| Jo's Boys | novel | 22 | 534,517 | 99,325 |
| Freckles | novel | 18 | 440,824 | 81,555 |
| Lulu's Library, Volume 2 (of 3) | collection | 11 | 270,647 | 51,526 |
| Morning Star | novel | 18 | 445,233 | 84,072 |
| Grandmother Dear: A Book for Boys and Girls | novel | 12 | 296,889 | 54,237 |
| Further Chronicles of Avonlea | collection | 15 | 373,671 | 68,846 |
| Hindu Tales from the Sanskrit | collection | 9 | 224,660 | 43,156 |
| Twilight Land | collection | 15 | 375,066 | 72,262 |
| The call of the wild | novel | 7 | 175,225 | 31,765 |
| The Pilot: A Tale of the Sea | novel | 35 | 877,611 | 154,538 |
| Hoodie | novel | 12 | 303,965 | 55,598 |
| The Last of the Mohicans; A narrative of 1757 | novel | 33 | 837,397 | 146,959 |
| The Talisman | novel | 28 | 714,359 | 124,268 |
| Sir Nigel | novel | 27 | 692,539 | 129,697 |
| A Girl of the Limberlost | novel | 25 | 643,950 | 119,774 |
| Aunt Jo's scrap-bag, Volume 6 | collection | 11 | 284,114 | 53,446 |
| Oswald Bastable and Others | collection | 15 | 389,447 | 72,695 |
| Five Children and It | novel | 11 | 287,068 | 53,501 |
| Clover | novel | 11 | 287,531 | 52,230 |
| The Lost World | novel | 16 | 418,501 | 75,546 |
| The Magic World | collection | 12 | 314,000 | 58,110 |
| The South Sea Whaler | novel | 15 | 394,125 | 72,642 |
| The Book of Romance | collection | 19 | 500,394 | 95,514 |
| On the Pampas; Or, The Young Settlers | novel | 18 | 474,571 | 87,946 |
| Nine Unlikely Tales | collection | 9 | 237,418 | 44,009 |
| The Merry Adventures of Robin Hood | collection | 22 | 582,241 | 110,307 |
| The Magic City | novel | 12 | 318,325 | 58,724 |
| Little Men: Life at Plumfield With Jo's Boys | novel | 21 | 558,295 | 104,837 |
| Cornelli | novel | 10 | 266,497 | 49,594 |
| Dream Days | collection | 8 | 213,893 | 38,021 |
| The Story of the Amulet | novel | 14 | 377,439 | 68,418 |
| The Poison Belt | novel | 6 | 162,608 | 29,155 |
| In the High Valley Being the fifth and last volume of the Katy Did series | novel | 10 | 271,587 | 49,315 |
| A Summer in a Canyon: A California Story | novel | 11 | 299,831 | 53,661 |
| New Treasure Seekers; Or, The Bastable Children in Search of a Fortune | novel | 13 | 356,425 | 66,896 |
| What Katy Did Next | novel | 11 | 308,204 | 56,313 |
| The House of Arden: A Story for Children | novel | 14 | 393,409 | 72,133 |
| The Phoenix and the Carpet | novel | 12 | 337,463 | 61,295 |
| The Mate of the "Lily"; Or, Notes from Harry Musgrave's Log Book | novel | 7 | 198,580 | 36,943 |
| Vinzi: A Story of the Swiss Alps | novel | 11 | 314,239 | 58,536 |
| Lulu's Library, Volume 3 (of 3) | collection | 9 | 257,430 | 48,499 |
| The Daisy Chain, or Aspirations | novel | 57 | 1,633,864 | 296,320 |
| An Old-Fashioned Girl | novel | 19 | 546,367 | 101,905 |
| Wonder-Box Tales | collection | 4 | 116,339 | 22,077 |
| Nine Little Goslings | collection | 9 | 262,414 | 47,989 |
| "Captains Courageous": A Story of the Grand Banks | novel | 10 | 293,735 | 52,481 |
| The Wouldbegoods: Being the Further Adventures of the Treasure Seekers | novel | 14 | 413,846 | 78,187 |
| Bonnie Prince Charlie : a Tale of Fontenoy and Culloden | novel | 20 | 601,948 | 111,704 |
| Chronicles of Avonlea | collection | 12 | 362,344 | 65,936 |
| Harding's luck | novel | 12 | 366,379 | 68,358 |
| Ernest Bracebridge: School Days | novel | 17 | 528,049 | 96,714 |
| The Caged Lion | novel | 19 | 591,963 | 105,916 |
| The Enchanted Castle | novel | 12 | 377,000 | 68,171 |
| Wulf the Saxon: A Story of the Norman Conquest | novel | 22 | 692,685 | 130,286 |
| Legends of the Middle Ages Narrated with Special Reference to Literature and Art | collection | 18 | 567,556 | 97,089 |
| The Book of Dragons | collection | 7 | 222,089 | 41,591 |
| Tom Brown's School Days | novel | 18 | 574,301 | 105,327 |
| At Agincourt | novel | 20 | 640,260 | 120,036 |
| Spinning-Wheel Stories | collection | 12 | 389,440 | 72,241 |
| The Pathfinder; Or, The Inland Sea | novel | 30 | 977,212 | 176,707 |
| In the Reign of Terror: The Adventures of a Westminster Boy | novel | 15 | 494,375 | 92,889 |
| Brothers of Pity and Other Tales of Beasts and Men | collection | 6 | 198,616 | 37,394 |
| With Lee in Virginia: A Story of the American Civil War | novel | 20 | 666,023 | 123,885 |
| The Trial; Or, More Links of the Daisy Chain | novel | 30 | 1,001,128 | 180,669 |
| New Chronicles of Rebecca | novel | 10 | 339,243 | 61,260 |
| The Master of Ballantrae: A Winter's Tale | novel | 13 | 454,237 | 85,305 |
| Rewards and Fairies | collection | 11 | 393,995 | 72,427 |
| The Laughing Prince: Jugoslav Folk and Fairy Tales | collection | 7 | 250,735 | 47,233 |
| The Deerslayer | novel | 32 | 1,179,097 | 212,036 |
| The Harvester | novel | 21 | 781,405 | 147,305 |
| Kim | novel | 15 | 576,189 | 104,533 |
| Maezli: A Story of the Swiss Valleys | novel | 9 | 346,147 | 63,641 |
| Michael O'Halloran | novel | 19 | 753,036 | 139,763 |
| Mary Marie | novel | 9 | 359,155 | 68,932 |
| Melchior's Dream and Other Tales | collection | 8 | 326,989 | 60,045 |
| Aunt Jo's scrap bag, Volume 2 | collection | 6 | 246,398 | 43,183 |
| Stalky & Co. | collection | 9 | 369,735 | 64,347 |
| The Adventures of Gerard | collection | 8 | 346,992 | 66,386 |
| Laddie: A True Blue Story | novel | 18 | 811,824 | 156,214 |
| The Red Book of Heroes | collection | 12 | 555,041 | 100,811 |
| The Three Admirals | novel | 19 | 947,268 | 171,908 |
| Tanglewood Tales | collection | 7 | 360,084 | 65,486 |
| The Brownies and Other Tales | collection | 5 | 260,914 | 48,034 |
| The Parent's Assistant; Or, Stories for Children | collection | 16 | 895,037 | 163,761 |
| Puck of Pook's Hill | collection | 5 | 311,342 | 57,611 |
| A Garland for Girls | collection | 6 | 381,588 | 71,490 |
| Tales of Folk and Fairies | collection | 14 | 274,592 | 53,845 |
| Fairy Tales Every Child Should Know | collection | 7 | 547,621 | 102,005 |
| Christmas-Tree Land | novel | 12 | 248,594 | 45,353 |
| The Story of Siegfried | novel | 22 | 410,876 | 74,750 |
| Flower Fables | collection | 9 | 185,305 | 33,848 |
| The Iron Horse | novel | 25 | 511,640 | 90,204 |
| Five Little Peppers at School | novel | 25 | 464,382 | 83,535 |
| A Round Dozen | collection | 13 | 258,592 | 47,165 |
| Lucy Maud Montgomery Short Stories, 1909 to 1922 | collection | 27 | 582,700 | 107,213 |
| Lulu's Library, Volume 1 (of 3) | collection | 12 | 258,905 | 49,628 |
| The Rectory Children | novel | 12 | 230,699 | 42,308 |
| The Palace in the Garden | novel | 12 | 219,590 | 41,345 |
| The Gorilla Hunters | novel | 25 | 506,859 | 91,794 |
| The Book of the Epic: The World's Great Epics Told in Story | collection | 20 | 423,709 | 72,442 |
| The Red Eric | novel | 28 | 538,650 | 96,766 |
| The Cuckoo Clock | novel | 11 | 202,923 | 36,867 |
| Gritli's Children | novel | 16 | 303,818 | 56,753 |
| The Red Romance Book | collection | 28 | 524,831 | 99,486 |
| Little Miss Peggy: Only a Nursery Story | novel | 12 | 211,457 | 39,199 |
| Five Little Peppers Grown Up | novel | 24 | 436,722 | 78,363 |
| Michael Strogoff; Or, The Courier of the Czar | novel | 32 | 540,743 | 93,594 |
| "Carrots:" Just a Little Boy | novel | 12 | 205,521 | 37,730 |
| The Carved Lions | novel | 12 | 211,068 | 39,957 |
| Peter the Whaler | novel | 36 | 637,439 | 119,151 |
| The Girls and I: A Veracious History | novel | 12 | 210,887 | 40,110 |
| The Little Duke: Richard the Fearless | novel | 12 | 217,629 | 39,865 |
| Lucy Maud Montgomery Short Stories, 1904 | collection | 8 | 253,225 | 46,296 |
| A Story of the Golden Age | novel | 23 | 371,312 | 68,265 |
| Catriona | novel | 30 | 520,980 | 100,391 |
| The Pirate City: An Algerine Tale | novel | 28 | 488,911 | 86,075 |
| The Junior Classics, Volume 7: Stories of Courage and Heroism | collection | 45 | 754,346 | 136,602 |
| Five Little Peppers and their Friends | novel | 28 | 473,399 | 84,981 |
| Mr. Midshipman Easy | novel | 41 | 763,378 | 138,910 |
| The Dog Crusoe and His Master: A Story of Adventure in the Western Prairies | novel | 28 | 479,300 | 86,012 |
| Lucy Maud Montgomery Short Stories, 1902 to 1903 | collection | 21 | 397,444 | 72,701 |
| A Chinese Wonder Book | collection | 15 | 255,218 | 47,687 |
| Lucy Maud Montgomery Short Stories, 1907 to 1908 | collection | 24 | 472,667 | 87,386 |
| David Balfour Being Memoirs Of His Adventures At Home And Abroad, The Second Part: In Which Are Set Forth His Misfortunes Anent The Appin Murder; His Troubles With Lord Advocate Grant; Captivity On The Bass Rock; Journey Into Holland And France; And Singular Relations With James More Drummond Or Macgregor, A Son Of The Notorious Rob Roy, And His Daughter Catriona | novel | 31 | 521,521 | 100,446 |
| The Stories Polly Pepper Told to the Five Little Peppers in the Little Brown House | collection | 26 | 435,129 | 80,241 |
| Ungava | novel | 36 | 629,945 | 112,853 |
| The Wonderful Garden; or, The Three Cs | novel | 23 | 384,373 | 69,237 |
| Lucy Maud Montgomery Short Stories, 1896 to 1901 | collection | 20 | 342,287 | 62,723 |
| Fairy Tales from Many Lands | collection | 9 | 169,676 | 33,042 |
| The Junior Classics, Volume 9: Stories of To-day | collection | 40 | 717,382 | 130,744 |
| Guy Mannering | novel | 57 | 933,837 | 161,198 |
| Toni, the Little Woodcarver | novel | 4 | 55,835 | 10,600 |
| Ben Pepper | novel | 28 | 468,088 | 85,263 |
| The fur country | novel | 43 | 716,188 | 125,455 |
| Five Little Peppers Abroad | novel | 28 | 448,369 | 81,146 |
| Eric Brighteyes | novel | 33 | 559,779 | 106,043 |
| Nada the Lily | novel | 36 | 582,938 | 112,922 |
| Five Little Peppers Midway | novel | 24 | 389,231 | 69,759 |
| The Adventures of Joel Pepper | novel | 27 | 438,598 | 80,174 |
| The Sunbridge Girls at Six Star Ranch | novel | 26 | 409,122 | 71,384 |
| The New-Year's Bargain | collection | 13 | 193,735 | 35,567 |
| Dick Sands, the Boy Captain | novel | 36 | 575,310 | 101,024 |
| The Burgess Bird Book for Children | collection | 20 | 391,974 | 73,710 |
| Myths of Greece and Rome Narrated with Special Reference to Literature and Art | collection | 30 | 582,412 | 100,838 |
| The Junior Classics, Volume 6: Old-Fashioned Tales | collection | 38 | 712,370 | 129,582 |
| Godfrey Morgan: A Californian Mystery | novel | 22 | 316,870 | 55,940 |
| Lucy Maud Montgomery Short Stories, 1905 to 1906 | collection | 31 | 488,953 | 90,309 |
| Aunt Jo's scrap-bag, Volume 5 | collection | 13 | 206,574 | 38,721 |
| Our Davie Pepper | novel | 31 | 472,110 | 86,001 |
| Tales of Bengal | collection | 16 | 228,405 | 39,508 |
| American Fairy Tales | collection | 12 | 173,707 | 31,739 |
| The Wizard | novel | 22 | 318,765 | 60,377 |
| Not Quite Eighteen | collection | 16 | 235,935 | 43,153 |
| The Wonder Clock; or, four & twenty marvellous Tales being one for each hour of the day | collection | 24 | 368,697 | 73,054 |
| The Master of the World | novel | 17 | 229,054 | 40,679 |
| Captain Mugford: Our Salt and Fresh Water Tutors | novel | 20 | 340,594 | 62,009 |
| Peter Simple; and, The Three Cutters, Vol. 1-2 | novel | 72 | 1,150,074 | 212,801 |
| The Story Girl | novel | 32 | 474,476 | 87,224 |
| Off on a Comet! a Journey through Planetary Space | novel | 43 | 586,539 | 100,277 |
| The house at Pooh Corner | collection | 10 | 141,229 | 25,547 |
| More Celtic Fairy Tales | collection | 18 | 287,082 | 56,708 |
| The Spartan Twins | novel | 7 | 108,221 | 20,039 |
| An Antarctic Mystery | novel | 26 | 445,245 | 78,988 |
| The Wonder-Child: An Australian Story | novel | 22 | 310,655 | 56,360 |
| The Swiss Twins | novel | 6 | 91,774 | 17,038 |
| In Search of the Castaways; Or, The Children of Captain Grant | novel | 66 | 891,722 | 154,609 |
| The Dutch Twins | novel | 7 | 102,989 | 19,621 |
| Poor Jack | novel | 51 | 754,378 | 142,113 |
| Robur the Conqueror | novel | 23 | 296,142 | 51,915 |
| Timothy's Quest A Story for Anybody, Young or Old, Who Cares to Read It | novel | 16 | 207,524 | 38,100 |
| The Black Arrow: A Tale of the Two Roses | novel | 32 | 404,132 | 73,997 |
| The Voyages and Adventures of Captain Hatteras | novel | 59 | 739,981 | 130,040 |
| Phronsie Pepper | novel | 28 | 389,208 | 70,568 |
| Bunyip Land: A Story of Adventure in New Guinea | novel | 42 | 553,298 | 104,093 |
| Myths of northern lands | collection | 26 | 498,017 | 86,471 |
| Waverley; or, 'Tis sixty years since | novel | 72 | 979,184 | 167,273 |
| Mopsa the Fairy | novel | 16 | 214,851 | 40,849 |
| When Patty Went to College | novel | 15 | 210,379 | 36,802 |
| Tales of Wonder Every Child Should Know | collection | 34 | 672,387 | 127,388 |
| Steve Young | novel | 42 | 596,697 | 109,897 |
| Dutch Fairy Tales for Young Folks | collection | 20 | 263,617 | 49,075 |
| The Fairy Ring | collection | 29 | 499,110 | 94,864 |
| Prince Ricardo of Pantouflia: Being the Adventures of Prince Prigio's Son | novel | 10 | 127,522 | 23,326 |
| Swiss Fairy Tales | collection | 24 | 307,916 | 56,663 |
| Legends of Switzerland | collection | 16 | 356,617 | 62,197 |
| Mother Carey's Chicken: Her Voyage to the Unknown Isle | novel | 47 | 631,434 | 116,170 |
| In the Mist of the Mountains | novel | 24 | 286,213 | 51,116 |

</details>

cleaning is not gentle. the base 56 books keep their original preprocessing verbatim; the 228 new books go through the expansion pipeline (`prepare_corpus.py`, pipeline v3):

- pinned Gutenberg download/verification (`fetch_gutenberg.py`) and Gutenberg front/back-matter stripping
- TOC-aware front/back-matter trimming, including contents/list-of-illustrations removal, title-page/preface trimming, endnotes/footnotes/glossary/publisher-catalogue/printer-colophon cuts, and protection of real chapter/story headings (including Roman-numeral headings and fully italic TOC entries)
- reflow of hard-wrapped paragraphs and typography normalization (curly quotes -> ascii, dashes, ligatures/accents, emphasis markers, html, footnote brackets)
- illustration captions/credits, PG `{{illust. caption=...}}` artifacts, numeric brace footnote markers, decorative separators, standalone page numbers, transcriber notes and inline source/credit lines removed
- automatic chapter/numbered/story/collection segmentation with quality gates, kind-aware heading scoring, explicit `novel`/`collection` labels in `data/expansion/books.json`, and deterministic story-level dedup
- cleaning results are cached in a gitignored `data/expansion/clean/` directory; cached entries are reused only when pipeline version and book metadata (including `kind`) still match, and `--rebuild-clean` forces a full rebuild

`split_data.py` never cuts a story or word:

- collections: deterministic (seed 42) shuffled selection of whole stories per book until ~10% of that book's characters; 173 validation documents across the 105 collections.
- the 179 novels: a contiguous suffix of whole chapters nearest ~10% of the book, so validation is a coherent held-out ending rather than scattered chapters; 450 validation chapters across the 179 novels. contiguous chapter boundaries are coarse, so a few books with very few chapters land higher (two small novels around 32-35% of that one book); overall validation is 10.1% of the corpus and no chapter is ever cut.
- every story is written as its own document separated by `<|endoftext|>` (`\n\n<|endoftext|>\n\n`) so the model learns where stories end and generation can stop on EOS.
- per-book `kind` (`novel` / `collection`) in the manifest drives the split strategy; `NOVEL_FILES` is only a legacy fallback for old manifests without `kind`.

## tokenizer

byte-level BPE trained only on `data/processed/train.txt` with HuggingFace `tokenizers`:

| | |
|---|---:|
| vocab size | 8,192 (id 0 = `<|endoftext|>`) |
| train tokens | 30,289,569 |
| val tokens | 3,383,361 |
| tokens / char | 0.257 (~3.89 chars/token) |
| round-trip | exact on train and val |
| files | `tokenizer/tokenizer.json` (BPE backend) + `tokenizer/vocab_bpe.json` (metadata) |

the EOS marker is handled explicitly as a special token during encode/decode, never learned as a merge. byte-level BPE has zero OOV tokens for arbitrary UTF-8. the legacy 79-token character tokenizer remains at `tokenizer/vocab.json` for inference with old char-level checkpoints; new training defaults to `TOKENIZER_FILE="tokenizer/vocab_bpe.json"`.

## config

model:

| knob | value |
|---|---:|
| `VOCAB_SIZE` | 8,192 |
| `BLOCK_SIZE` | 512 |
| `N_EMBD` | 640 |
| `N_HEAD` | 10 (head dim 64) |
| `N_LAYER` | 24 |
| `DROPOUT` | 0.25 |
| params | 128,987,392 |

optimization:

| knob | value |
|---|---:|
| optimizer | AdamW (fused on cuda) |
| betas | (0.9, 0.95) |
| lr | 5e-4 -> 5e-5 cosine |
| warmup | 800 steps |
| weight decay | 0.2, weight matrices only (no decay on biases/LayerNorm) |
| grad clip | 1.0 |
| label smoothing | 0.05 on training loss only (eval loss unsmoothed) |
| batch / tokens per step | 8 x 512 = 4,096 (4 per GPU on 2x T4) |
| max steps | 50,000 |
| total token passes | 204.8M (~6.8 epochs over 30.3M train tokens) |
| eval | every 250 steps, 32 fixed evenly-spaced windows per split |
| checkpoints | every 1000 steps + `best.pt` on every val improvement |
| early stop | disabled by default so the full 50k schedule runs (`EARLY_STOP_PATIENCE=0`) |
| amp | fp16 + GradScaler on T4, native bf16 on Ampere+ (compute capability >= 8) |
| compile | `torch.compile` default mode on cuda, fixed static shape, warmup with eager fallback |
| DDP | gradient all-reduce compressed to fp16 on T4 / bf16 on Ampere+ |

generation defaults:

| knob | value |
|---|---:|
| `GENERATE_MAX_TOKENS` | 600 |
| `TEMPERATURE` | 0.8 |
| `TOP_K` | 40 |
| `TOP_P` | 0.95 |
| `REPETITION_PENALTY` | 1.1 |
| `SEED` | 42 |

where the params live:

| piece | params | share |
|---|---:|---:|
| `word_pot` token embedding (8,192 x 640) | 5,242,880 | 4.06% |
| `spot_pot` position embedding (512 x 640) | 327,680 | 0.25% |
| 24 x `MagicBlock` | 118,164,480 | 91.61% |
| `final_soup` LayerNorm | 1,280 | 0.001% |
| `head` output projection (640 -> 8,192) | 5,251,072 | 4.07% |
| **total** | **128,987,392** | **100%** |

no weight tying: embeddings + head are ~10.5M params (8.1%); the old char model could ignore tying because the head was tiny, but with an 8,192-token vocab the output head matters.

## model

`TaleWizard` (aliased `GPT`) is a standard pre-LN decoder:

```
ids -> word_pot[ids] + spot_pot[0..t-1] -> dropout
    -> 24 x MagicBlock (causal attention + 4x GELU MLP, pre-LN, residual)
    -> final_soup LayerNorm -> head -> logits over 8,192 BPE tokens
```

attention keeps the `nn.MultiheadAttention` parameter layout (`attn.in_proj_weight`, `attn.in_proj_bias`, `attn.out_proj`) so checkpoints stay conventional, but the forward pass pulls those weights directly into `F.scaled_dot_product_attention(..., is_causal=True)`. on cuda T4 this reaches the memory-efficient/fused SDPA path instead of materializing a 512x512 mask 24 times per step.

init is GPT-2 style: normal(0, 0.02) for embeddings/linears/projections, zeros for biases, LayerNorm at (1, 0), and residual output projections (`attn.out_proj`, `mlp.2`) scaled to `0.02 / sqrt(2 * 24) = 0.002887`. initial cross-entropy is ~ln(8192) ~= 9.01.

positions are a learned absolute table (`spot_pot`, 512 x 640). training crops are random 512-token windows, so position 0 means "first slot of this crop", not "start of a story". generation uses a KV cache layer-by-layer; when the cache reaches the 512-token context it re-anchors on the recent half of the generated text, so stories can run past 512 tokens without recomputing everything.

## training

50,000 steps x 4,096 tokens = 204.8M token passes. the 30.3M-token train split means ~6.8 epochs, ~158.5 PFLOPs of nominal compute (`6ND`). that is more than 4.4x the unique text per epoch compared with the old 26M-char baseline while keeping a comparable overall compute budget.

speed and memory path:

- **token cache**: `train.py` builds `data/processed/train.bin` / `val.bin` (uint16) once from the tokenizer and split hashes, validates EOS counts + exact decode round-trip, then memmaps them. on cuda each stream (30.3M / 3.38M tokens <= 50M limit) is copied once into a GPU-resident long tensor so batches are one indexing op with zero host transfer per step. larger corpora fall back to pinned host memory (override `GPU_DATA_TOKENS`).
- **fixed shapes**: training and eval both run at `LOCAL_BATCH_SIZE x 512`, so `torch.compile(mode=default, dynamic=False)` specializes one graph. compile wraps the DDP model so TorchDynamo's built-in DDPOptimizer splits backward at bucket boundaries and overlaps all-reduce with backward compute. a one-time no-sync warmup runs forward+backward (weights/optimizer untouched, grads discarded) and falls back to eager on all ranks if any rank fails.
- **DDP**: 2x T4 uses `torch.distributed.run`, usually `--nproc_per_node=2`, splitting the global batch (4 per GPU) and averaging gradients. `fp16_compress_hook` is used on T4 and `bf16_compress_hook` on native Ampere+ so gradient communication matches the AMP dtype.
- **fused optimizer**: AdamW uses `fused=True` on CUDA; `zero_grad(set_to_none=True)` frees gradient buffers; grad clipping and stats avoid extra host syncs.
- **eval**: 32 fixed evenly-spaced windows per split, sharded across DDP ranks in static chunks with padded rows masked out of the loss and one all-reduce per split. eval runs at step 0 before training, which also warms the eval graph.
- **atomic checkpoints**: written to `.tmp` then `os.replace`d. `best.pt` is saved whenever val improves; `model.pt` carries model + optimizer + scaler + step + best_val + best_step. an interrupted run saves a resume checkpoint in `finally`. resume checkpoints are written every 1000 steps to cut synchronous multi-GB disk writes (only a few minutes of progress at risk).

correctness / resume guarantees:

- `train.py` refuses to start on missing split/tokenizer, vocab size mismatch, wrong BPE EOS handling, EOS count mismatch, or encode/decode round-trip mismatch.
- checkpoints record architecture shape + tokenizer identity (`kind`, `vocab_size`, `eos_token`, `eos_id`, sha256 of vocab metadata + backend tokenizer file); resume checkpoints also record train/val hashes. resume fails loudly on any architecture or tokenizer mismatch; use a fresh `CHECKPOINT_DIR` instead.
- resume restores weights, optimizer, scaler, step and best val/step. optimizer state is kept while current weight decay/betas are applied, and lr is recomputed from the current step and `MAX_STEPS`. dropout, label smoothing, lr, wd and steps can be changed for a new stage without a shape mismatch.
- legacy weight-only or char-tokenizer checkpoints are rejected by `train.py` for safety; `generate.py` still loads them for inference.
- RNG state is not saved, so a resumed run is not bit-identical to an uninterrupted one. cross-rank/GPU nondeterminism also applies; val windows and seeds are deterministic.
- `model.pt` is written at step 0 too, so a crash after the initial best checkpoint still resumes cleanly. a directory with `best.pt` but no `model.pt` raises instead of silently overwriting it.

previous observed baseline run on the old 26M-char corpus (2x T4, seed 42): val loss bottomed out at 3.6017 at step 8,500, then climbed to 4.0669 by step 40,000 while train loss fell to 0.8312. the 5x expanded corpus and retrained tokenizer are intended to reduce that overfitting; the new run's best checkpoint should be selected from validation, not assumed.

runtime overrides (env vars): `MAX_STEPS`, `EVAL_INTERVAL`, `EVAL_ITERS`, `SAVE_INTERVAL`, `LOG_INTERVAL`, `BATCH_SIZE`, `BLOCK_SIZE`, `EARLY_STOP_PATIENCE`, `LABEL_SMOOTHING`, `CHECKPOINT_DIR`, `TOKENIZER_FILE`, `TORCH_COMPILE=0`, `TORCH_COMPILE_MODE`, `DDP_COMPRESS=0`, `GPU_DATA_TOKENS`, `START_STEP` (advance step pointer using checkpoint weights/optimizer; requires an existing resume checkpoint).

## generation

`generate.py` prefers `best.pt`, then `model.pt`, defaulting to `checkpoints_bpe/` and falling back to legacy `checkpoints/` when no `CHECKPOINT_DIR` override is set.

```bash
python3 generate.py
python3 generate.py "Once upon a time" 600 0.8 40 0.95 1.1 42
```

positional args (all optional): `prompt`, `max_new_tokens`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `seed`. `-h` / `--help` prints the usage and defaults without loading a checkpoint. `temperature=0` selects greedy decoding. BPE and legacy char checkpoints are both supported: architecture is read from checkpoint `config`, and the matching tokenizer is located/validated by metadata (or inferred by vocab size for old weight-only checkpoints).

sampling uses temperature, top-k, top-p, repetition penalty and a KV cache. token ids that would decode to invalid/control text (stray byte fragments, replacement chars, control codes) are masked out of sampling so output stays clean UTF-8. generation stops on `<|endoftext|>` or after `max_new_tokens`, then trims back to the last complete sentence at a real sentence boundary with balanced quotes (with abbreviation/initial handling); if no sentence boundary exists it falls back to a whole-word cut plus `...`, never mid-word. the prompt is always preserved.

## files

| file | job |
|---|---|
| `fetch_gutenberg.py` | download/verify pinned Gutenberg candidates -> `data/expansion/fetch_manifest.json` |
| `prepare_corpus.py` | expansion pipeline: base snapshot, validated clean cache, TOC/front/back trimming, segmentation, dedup, diversity caps, selection -> `data/processed/combined.txt` + `manifest.json` + reports |
| `prepare_data.py` | cleaner/segmenter for the original 56-book base corpus (used to create `data/expansion/base/`) |
| `data/expansion/books.json` | 461 pinned candidate books (id, title, author, group, kind, priority, source) |
| `data/expansion/base/` | immutable original 56-book snapshot (combined.txt + manifest.json) |
| `data/expansion/clean/` | per-book cleaning cache (regenerated, gitignored) |
| `split_data.py` | manifest-kind-driven story-aware 90/10 split (EOS-separated docs) -> `train.txt` / `val.txt` / `split_manifest.json` (reads gzipped corpus too) |
| `data/processed/` | prepared corpus + split (`combined.txt.gz`, `train.txt.gz`, `val.txt.gz`, manifests); gzipped to stay under GitHub's 100 MB file limit |
| `tokenizer/tokenizer.py` | unified BPE + legacy char tokenizer: encode/decode, explicit EOS handling, save/load |
| `tokenizer/train_tokenizer.py` | train byte-level BPE on train split only -> `tokenizer/tokenizer.json` + `tokenizer/vocab_bpe.json`, with round-trip/EOS checks |
| `model/transformer.py` | `MagicBlock`, `TaleWizard` / `GPT`, causal SDPA, KV-cache generation, top-k/top-p/penalty sampler, blocked-id mask |
| `train.py` | uint16 token cache, GPU-resident data, AMP, `torch.compile`, DDP + dtype-matched grad compression, sharded eval, atomic checkpoints, metadata checks, resume, early stop |
| `generate.py` | load BPE or legacy char checkpoint, sample, block invalid tokens, clean EOS/sentence trim |
| `config.py` | all hyperparameters above |
| `tests/` | unit checks for generation cleanup |
| `requirements.txt` | `torch>=2.1`, `tokenizers>=0.15`, `numpy>=1.24` |

## run it

the prepared expanded corpus, split and BPE tokenizer are included, so a fresh training run is one command from the repo root:

```bash
python3 train.py
python3 generate.py "Once upon a time"
```

processed text files are stored gzipped (`data/processed/combined.txt.gz`, `train.txt.gz`, `val.txt.gz`) so every tracked file stays below GitHub's 100 MB limit; `train.py` and `split_data.py` read `.txt` or `.txt.gz` transparently. the token cache rebuilds automatically once on first run from the split (~40s CPU) and is then reused. resume is automatic from `checkpoints_bpe/model.pt` when present; to extend a run change `MAX_STEPS`, for a new stage use a fresh `CHECKPOINT_DIR`. early stopping is off by default so the full 50k schedule runs; set `EARLY_STOP_PATIENCE=2500` to re-enable it.

### kaggle gpu (2x T4)

in a fresh Kaggle notebook, clone the repo and run the full 50k schedule across both GPUs with DDP (global batch stays 8, 4 per GPU):

```bash
git clone https://github.com/varpsilon/tinytale.git
cd tinytale
nvidia-smi
PYTHONUNBUFFERED=1 python3 -m torch.distributed.run --standalone --nproc_per_node=2 train.py
```

what to expect on Kaggle:

- first launch builds the uint16 token cache once from the gzipped split (~30.3M train / 3.38M val tokens), then each rank copies its train/val token stream into GPU-resident tensors (`33.7M` tokens each, within the default `GPU_DATA_TOKENS=50000000` limit) for zero-host-transfer batches.
- `prepare_corpus.py` and `split_data.py` keep the gzipped tracked copies in sync on every rebuild; uncompressed `.txt` files are local conveniences and gitignored.
- a fresh clone starts at step 0 in `checkpoints_bpe/`. checkpoints from the old 26M-char run are not compatible with the retrained tokenizer; use a fresh clone or remove/rename `checkpoints_bpe/` (or set `CHECKPOINT_DIR=checkpoints_bpe_5x`) before starting.
- this is a full 50,000-step run (~6.8 epochs over 30.3M train tokens); save/download `checkpoints_bpe/` before the Kaggle session ends. to resume in a later session, put `checkpoints_bpe/model.pt` (+ `best.pt`) back in the repo root and rerun the same command; train.py validates tokenizer/data hashes and resumes optimizer/scaler/step.
- generate while a `best.pt` exists: `python3 generate.py "Once upon a time" 600 0.8 40 0.95 1.1 42 | tee my_first_story.txt`.
- single-GPU fallback: `PYTHONUNBUFFERED=1 python3 train.py`. no CUDA? force a tiny CPU smoke with the snippet below.

full rebuild from pinned Gutenberg raw books (only needed if you change cleaning/splitting/tokenizer):

```bash
python3 fetch_gutenberg.py --verify
python3 prepare_corpus.py --rebuild-clean
python3 split_data.py
python3 tokenizer/train_tokenizer.py
python3 train.py
```

`prepare_corpus.py` preserves the original base snapshot in `data/expansion/base/` so the base 56 books remain byte-for-byte unchanged, and writes both `combined.txt` and the tracked `combined.txt.gz`. without `--rebuild-clean`, unchanged books are loaded from the validated clean cache. `split_data.py` likewise refreshes `train.txt.gz` / `val.txt.gz`. do not run `prepare_data.py` after expansion unless you intend to rebuild the original 56-book base corpus.

to test a quick tiny model on CPU without touching the production config:

```bash
MAX_STEPS=2 EVAL_INTERVAL=1 EVAL_ITERS=2 SAVE_INTERVAL=2 BATCH_SIZE=2 BLOCK_SIZE=64 \
TORCH_COMPILE=0 CHECKPOINT_DIR=/tmp/tinytale_smoke python3 - <<'PY'
import runpy, config
config.N_EMBD, config.N_HEAD, config.N_LAYER, config.DROPOUT = 64, 4, 2, 0.0
config.WARMUP_STEPS = 2
runpy.run_path("train.py", run_name="__main__")
PY
CHECKPOINT_DIR=/tmp/tinytale_smoke python3 generate.py "Once upon a time" 40
```

run the unit tests (stdlib `unittest`, no extra install):

```bash
python3 -m unittest
```
