#!/bin/bash

if [ $1 == "to_easley" ]; then
  scp $PWD/*.py easley:/users/xbarr/CS442/research-project/
  scp $PWD/submit.sbatch easley:/users/xbarr/CS442/research-project/

elif [ $1 == "from_easley" ]; then
  echo "Nothing set up yet..."
else
  echo "Usage: transfer.bash [to|from]"
fi