#!/system/bin/sh
# vocom-llm wrapper: strip LFM2.5 chat junk, cap reply at 25 words,
# prefer cutting at a sentence end (>=8 words) so replies finish cleanly.
# Kill generator early via SIGPIPE once the cap is reached.
DIR=$(dirname "$0")
"$DIR/vocom-llm.real" "$@" 2>/dev/null \
  | sed -e 's/[Hh]ere.s a response in English[:.] */ /g' \
        -e 's/[Ll]et me know if.*//' \
        -e 's/😊//g' \
        -e 's/^"//; s/"$//' \
  | awk '{for(i=1;i<=NF;i++){w[++n]=$i; if($i~/[.!?]$/)e=n; if(n>=25)exit}}
         END{c=(e>=8)?e:n; for(i=1;i<=c;i++)printf "%s%s",(i>1?" ":""),w[i]; print ""}'
exit 0
