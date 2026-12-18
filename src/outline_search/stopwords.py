"""Stopwords removed from the *query* side of full-text search (German, English, Catalan).

Full-text search ORs the query terms with the `simple` configuration (no stemming, no
stopwords — so identifiers and mixed-language text stay intact in the index). Without this
list, function words like "zu", "um", "the" match nearly every chunk and push long texts up
the ranking. Only the query is filtered; documents are indexed unchanged, and the vector side
still sees the full query.

Deliberately limited to function words (articles, pronouns, prepositions, conjunctions,
auxiliaries, common particles). Lexemes are lowercase, as produced by the `simple` parser.
"""

GERMAN = frozenset(
    """
aber alle allem allen aller alles als also am an ander andere anderem anderen anderer
anderes auch auf aus bei beim bin bis bist da damit dann das dass dem den denn der des dessen
die dies diese diesem diesen dieser dieses doch dort du durch ein eine einem einen einer eines
er es etwas euch euer eure für gegen hab habe haben hat hatte hatten hier hin hinter ich ihm
ihn ihnen ihr ihre ihrem ihren ihrer im in ins ist ja jede jedem jeden jeder jedes jetzt kann
kein keine keinem keinen keiner können könnte man manche mein meine meinem meinen meiner mich
mir mit muss müssen nach nicht nichts noch nun nur ob oder ohne sehr sein seine seinem seinen
seiner seit sich sie sind so solche soll sollte sondern sonst über um und uns unser unsere
unter vom von vor war waren warum was weil welche welchem welchen welcher welches wenn wer
werde werden wie wieder will wir wird wo wollen worden wurde würde zu zum zur zwischen
""".split()
)

ENGLISH = frozenset(
    """
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers herself him himself his how i if in into is it its itself
just me more most my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
""".split()
)

CATALAN = frozenset(
    """
a al als amb aquell aquella aquelles aquells aquest aquesta aquestes aquests així com d de del
dels des el ell ella elles ells els em en ens entre era eren és es esta està estan estat et ha
han havia he hi ho i jo la les li lo me meu meva meus meves mes més molt molta molts nosaltres
o on per però perquè pel pels qual quan que què se seu seva seus seves si sí sense sobre som
són també te teu teva tu un una unes uns us vosaltres vostra vostre
""".split()
)

STOPWORDS: frozenset[str] = GERMAN | ENGLISH | CATALAN
