
from pulsedata.data import Data, Scan, Gaze

# folder = '2018-06-04T091744'
folder = '2018-06-19T135911'

data = Data(folder)
scan = Scan(data)
gaze = Gaze(scan)