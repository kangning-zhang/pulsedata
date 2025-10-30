

from usgazenet.datasets import SPData

scan_id_list = ['2018-08-30T084358']

dataset = SPData(scan_id_list)

frame, label = dataset[0]
pass