#!/bin/bash

if [ $# -ne 2 ]; then
    echo "Użycie: $0 <folder> <nowa_nazwa>"
    exit 1
fi

target=$1
newname=$2

if [ ! -d "$target" ]; then
    echo "Błąd: '$target' nie jest folderem"
    exit 1
fi

# Przebieg 1: nazwy tymczasowe (ukryte, więc glob "*" ich nie złapie)
tmp_files=()
tmp_orig=()
tmp_ext=()
i=0
for f in "$target"/*; do
    [ -f "$f" ] || continue
    base=$(basename "$f")
    ext=""
    if [[ "$base" == *.* && "$base" != .* ]]; then
        ext=".${base##*.}"
    fi
    i=$((i + 1))
    tmp="$target/.rename_tmp_$$_${i}${ext}"
    mv -- "$f" "$tmp" || { echo "Błąd przy: $base"; exit 1; }
    tmp_files+=("$tmp")
    tmp_orig+=("$base")
    tmp_ext+=("$ext")
done

# Przebieg 2: nazwy docelowe
for idx in "${!tmp_files[@]}"; do
    n=$((idx + 1))
    final="$target/${newname}_${n}${tmp_ext[$idx]}"
    mv -n -- "${tmp_files[$idx]}" "$final" || { echo "Błąd przy: ${tmp_orig[$idx]}"; exit 1; }
    echo "${tmp_orig[$idx]} -> ${newname}_${n}${tmp_ext[$idx]}"
done