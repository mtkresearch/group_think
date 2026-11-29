#!/bin/bash
I=1
while true; do
    
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 3
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 1
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 2
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 4
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 5
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 6
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 7
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 8
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 9
    python3 llmonk/generate-bloons/task_coding_refactored.py $I 10
    #break
    ((I++))
    sleep 10
done
