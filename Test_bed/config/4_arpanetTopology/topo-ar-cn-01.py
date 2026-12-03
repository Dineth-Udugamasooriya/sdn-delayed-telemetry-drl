#!/usr/bin/python

from mininet.net import Containernet
from mininet.node import RemoteController, OVSSwitch
from mininet.cli import CLI
from mininet.link import TCLink
from mininet.log import info, setLogLevel

setLogLevel('info')
info('*** Starting ARPANET Topology (20 nodes, 32 links)\n')

net = Containernet(controller=lambda name: RemoteController(name,ip='172.23.0.2'),switch=OVSSwitch)

info('*** Adding controller\n')
net.addController('c0')

info('*** Adding docker containers\n')
d1 = net.addDocker('d1', ip='10.0.1.1/16', dimage="ubuntu22")    # UCLA
d2 = net.addDocker('d2', ip='10.0.1.2/16', dimage="ubuntu22")    # SRI
d3 = net.addDocker('d3', ip='10.0.1.3/16', dimage="ubuntu22")    # UCSB
d4 = net.addDocker('d4', ip='10.0.1.4/16', dimage="ubuntu22")    # Stanford
d5 = net.addDocker('d5', ip='10.0.2.1/16', dimage="ubuntu22")    # Illinois
d6 = net.addDocker('d6', ip='10.0.2.2/16', dimage="ubuntu22")    # CMU
d7 = net.addDocker('d7', ip='10.0.3.1/16', dimage="ubuntu22")    # BBN
d8 = net.addDocker('d8', ip='10.0.3.2/16', dimage="ubuntu22")    # MIT
d9 = net.addDocker('d9', ip='10.0.3.3/16', dimage="ubuntu22")    # NBS
d10 = net.addDocker('d10', ip='10.0.3.4/16', dimage="ubuntu22")  # RADC

info('*** Adding switches\n')
s1 = net.addSwitch('s1',protocols='OpenFlow13')     # UCLA
s2 = net.addSwitch('s2',protocols='OpenFlow13')     # SRI
s3 = net.addSwitch('s3',protocols='OpenFlow13')     # UCSB
s4 = net.addSwitch('s4',protocols='OpenFlow13')     # Utah
s5 = net.addSwitch('s5',protocols='OpenFlow13')     # Stanford
s6 = net.addSwitch('s6',protocols='OpenFlow13')     # RAND
s7 = net.addSwitch('s7',protocols='OpenFlow13')     # SDC
s8 = net.addSwitch('s8',protocols='OpenFlow13')     # Ames

s9 = net.addSwitch('s9',protocols='OpenFlow13')     # Illinois
s10 = net.addSwitch('s10',protocols='OpenFlow13')   # Case
s11 = net.addSwitch('s11',protocols='OpenFlow13')   # CMU
s12 = net.addSwitch('s12',protocols='OpenFlow13')   # Burroughs

s13 = net.addSwitch('s13',protocols='OpenFlow13')   # BBN
s14 = net.addSwitch('s14',protocols='OpenFlow13')   # MIT
s15 = net.addSwitch('s15',protocols='OpenFlow13')   # Harvard
s16 = net.addSwitch('s16',protocols='OpenFlow13')   # Lincoln
s17 = net.addSwitch('s17',protocols='OpenFlow13')   # NBS
s18 = net.addSwitch('s18',protocols='OpenFlow13')   # ETAC
s19 = net.addSwitch('s19',protocols='OpenFlow13')   # RADC
s20 = net.addSwitch('s20',protocols='OpenFlow13')   # Mitre

info('*** Creating host links\n')
net.addLink(d1, s1)
net.addLink(d2, s2)
net.addLink(d3, s3)
net.addLink(d4, s5)
net.addLink(d5, s9)
net.addLink(d6, s11)
net.addLink(d7, s13)
net.addLink(d8, s14)
net.addLink(d9, s17)
net.addLink(d10, s19)

info('*** Creating west coast links\n')
net.addLink(s1, s2)      # UCLA - SRI
net.addLink(s1, s3)      # UCLA - UCSB
net.addLink(s1, s6)      # UCLA - RAND
net.addLink(s1, s7)      # UCLA - SDC
net.addLink(s2, s3)      # SRI - UCSB
net.addLink(s2, s4)      # SRI - Utah
net.addLink(s2, s5)      # SRI - Stanford
net.addLink(s5, s8)      # Stanford - Ames
net.addLink(s6, s7)      # RAND - SDC
net.addLink(s4, s8)      # Utah - Ames
net.addLink(s3, s7)      # UCSB - SDC
net.addLink(s5, s4)      # Stanford - Utah

info('*** Creating midwest links\n')
net.addLink(s9, s10)     # Illinois - Case
net.addLink(s10, s11)    # Case - CMU
net.addLink(s11, s12)    # CMU - Burroughs
net.addLink(s9, s12)     # Illinois - Burroughs

info('*** Creating north-east links\n')
net.addLink(s13, s14)    # BBN - MIT
net.addLink(s13, s15)    # BBN - Harvard
net.addLink(s13, s19)    # BBN - RADC
net.addLink(s14, s16)    # MIT - Lincoln
net.addLink(s14, s15)    # MIT - Harvard
net.addLink(s15, s17)    # Harvard - NBS
net.addLink(s16, s19)    # Lincoln - RADC
net.addLink(s17, s18)    # NBS - ETAC
net.addLink(s17, s20)    # NBS - Mitre
net.addLink(s18, s20)    # ETAC - Mitre
net.addLink(s18, s19)    # ETAC - RADC

info('*** Creating long-haul links (shaped)\n')
net.addLink(s4, s9, cls=TCLink, delay='90ms', bw=2)    # Utah - Illinois
net.addLink(s7, s9, cls=TCLink, delay='110ms', bw=1)   # SDC - Illinois
net.addLink(s10, s13, cls=TCLink, delay='45ms', bw=2)  # Case - BBN
net.addLink(s11, s20, cls=TCLink, delay='60ms', bw=1)  # CMU - Mitre
net.addLink(s12, s19, cls=TCLink, delay='55ms', bw=1)  # Burroughs - RADC

info('*** Starting network\n')
net.start()
info('*** Testing connectivity\n')
net.ping([d1, d2, d3, d4, d5, d6, d7, d8, d9, d10])
info('*** Running CLI\n')
CLI(net)
info('*** Stopping network')
net.stop()
