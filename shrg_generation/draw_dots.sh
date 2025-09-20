#!/usr/bin/env bash

# Input is currentState($1) and totalState($2)
ProgressBar() {
    let _progress=$(( ${1} * 100 / ${2} ))
    let _done=$(( ( _progress * 4) / 10 ))
    let _left=$(( 40 - _done ))
    # Build progressbar string lengths
    _fill=$(printf "%${_done}s" | tr ' ' '#')
    _empty=$(printf "%${_left}s")

    # Build progressbar strings and print the ProgressBar line
    # Progress : [########################################] 100%
    printf "\\rProgress : [${_fill}${_empty}] ${_progress}%%"
}

total_count=$(find "$1" -regex '.*\.\(dot\|DOT\)' | wc -l)
finished_count=0
find "$1" -regex '.*\.\(dot\|DOT\)' | while read -r file; do
    dot -Tsvg "$file" > "${file%*.dot}.svg"
    finished_count=$(( finished_count + 1))
    ProgressBar ${finished_count} "${total_count}"
done

total_count=$(find "$1" -name '*.svg' | wc -l)
finished_count=0
find "$1" -name '*.svg' | while read -r file; do
    name=${file%*.svg}
    directory=$(dirname $name)
    filename=$(basename $name)
    newname=$(printf '%s/%05d.svg' "$directory" "$filename")
    mv "$file" "$newname"

    ProgressBar ${finished_count} "${total_count}"
done
