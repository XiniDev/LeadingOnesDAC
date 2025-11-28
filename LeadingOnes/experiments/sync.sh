exp="default"
rsync -zarv --include="*/" --include="evaluations.npz" --exclude="*" nttd-sc122@login.cirrus.ac.uk://work/sc122/sc122/nttd-sc122/LeadingOnesDACNew/experiments/$exp ./$exp
rsync -zarv --include="*/" --include="config.yml" --exclude="*" nttd-sc122@login.cirrus.ac.uk://work/sc122/sc122/nttd-sc122/LeadingOnesDACNew/experiments/$exp ./$exp
