"""A mail-specific, single confirmation followed by verified mailbox cleanup."""
import base64
from copy import copy
from datetime import date
from time import monotonic, sleep

import cv2
import numpy as np

from module.atom.click import RuleClick
from module.base.action_result import ActionStatus
from module.exception import TaskRecoveryFailed
from module.logger import logger
from tasks.DailyTrifles.mail_illustration import (
    SAFE_ROI as ILLUSTRATION_SAFE_ROI,
    illustration_state,
    dismiss_illustration_once,
)

# Exact native crops from the user's mail preview. Never a generic Confirm.
ANCHORS = ((540, 61, 209, 45, 'iVBORw0KGgoAAAANSUhEUgAAANEAAAAtCAAAAAAVAdFRAAAZ10lEQVRoBWXBB3Bd150f4N/vnHtffw/toRAgCBawgr2TEptEiaJIyU2WLNmOa+yR5cR27GRtbxJ7M5nMTrKZ2dk4TnbXcWRZLmoULYkixS52UmwgWMACAiAKCaLX9+6795x/Hki6xd/H1cb3AwsI8kxOHgAU7iMAIe4h/ojIIwBCKAQoFAGJBwQEQOQJ/pIgjxYgYAlQAAhAAIIHCIqlttYCISWixIpSWsGKVRQrio4SFiUIwciADyE3GC/n+cZ6AGgFf4Yg/gRxHwXEjGnJ/hstAAghKaCliECUwp8g8gTjREBCAFiQsACVCJEnIEWgjQCIFOUGLAQAlQCgUaIQjiKXszSiCAfWAyUPhIgOF0ddeKNZCwFXB4GX860NkCcYRwCEII8EQAFACKhgcR9Tzy1P9l86UR8gj0oAiEAslEAp/JGAlKmThpv6rIAEBCKAUm44FIkO9Vnc5xgLJxRLJJITyvyb1zqQR4JCsa6O2IjOZH2rYa1VbkQGhSIUUGxIe+FY2Iz5IlSKqzPW93JiBXkCkAUr5jvdbbduD0JAAqAgjwApuE9Q9Z25RKbxzXqDPIKACIxKxvqzShH3CayAqvhTK3t2Hc7G9WggWjFWXGzcRFEypBM955ozEOWE3Wg4EomnigqL0xPi0rn7nSwBuhChhBzSj1nP5FRImYxP7cIDxBKAiENjtZbAgKTipj7fz3kGgjwhkHz4i4UKI41HL9z1AOIPiHsU8kSS/2JpcRi5m/9pUACQAAQ2SMwqu9Hp2pyBiFDE0lVZvfmZKjnxf+5Mj93KREtSTvGsqnBh0sW4E683BeGSyoJkUUm6tDCCBxr++x0AOkrLKF2HI9nCMHKDWSoTBMjTRF6AcUJYKitCinBrt+/nPGMF94XrflBA5I1derNp1FIAEH9AKOSJoHDl4zMVvP9ydcQCSqCt0ARFy1Le7Sk9V/usLxQqFS8Ot4Z/PN3FldcurI6MuDOnl6U0/sQr+3qnPr0Rf85c+GkbALcwZYJIOOz4g3djxRwc8iwIAUBauHEMBHBEhAAFYgEIHxswvpczIrhv+jfqcJ94b743KBhH/B5BABQLcOtnimFOnDnVDxJMjFgYU71pamU6NPTu7/rhRjLJdGmhG/TXPl0AnH51dAHL15bh//Pygd7Zz6zAn5GO998WQiI1k6W/L4hKbmzArcz0Gk2oiHgWEAu3pLC/ZzQiYqmtjINAuCZjctlAxBLjJj212cUDkjn/2xuCPOKPFPJEWDF5xbIiwPPfOtgNVfi5RV1H/IlTqhJaK8rd93/rzioH0SdVKralREFazgaZ3oLNVfg9yQ6NGffcB5029fBXXfypPW93mXgyPJgpmqDGpKKpx1fKKRkbBaEiKQxkIUJI0eTczf6IiIXyJc9CYPlQzvd8Y8USecWPPFMIyK678xZoAGMN7zQEuI8CgBAFOEVTpkxLJxIxB3m732uGO/XH8dyQhCNqrGNiXMOc/vntugo13JYpqw4tXOwC8DKSPXViw8JSiojG7cbbrW0mxOEhH2rCpqc0AL+/rSe1XAPv7RwKEiXxnq6MW7z0kVSm8WiHCCgCqkgcQxnAUtlwsek1jlgRGFixxkKEqz0/MHmCvPDaj08DcHJb56SHVpQAGLt88OwAQPyJorpFpamCVJi4b9veDnGm/y0B5G7fGPWeiCuYy29fq6hWTW0FtanU0wVEQ9fkqUp6z96JxyOuXhTi2OGbt65kwhRlgVD5qk3FOnv46BDnv+Ait+fIaPdYpKSoqKysrHyCwlDDh9eFNAKQYfEMiDyxorXRRhMKIvANEOfKXGACG1gLQC3+2CIHtvH1i6PhiaseLwWQbT13ulHwR8S0J9dG8YBkb9080pwxatJ/ThLB9cu9UvVYGMHty/VNiUnq3PCkCv3QCuDG+1dnra1zMPSzVlVcWvRJFwPvXB9oyYWVAELo9F9Ncnve3CfJVV9yMfjGTlj1TGUymUpFiLzud48oE1AMIYAFqCxAWIVxikKQIghVc1lgTGCtEQGmfmJlArkb75weA1j+xJYYARloONIwLACI+6Zs3YR7ZLTrTnvrzR6fkIq/nqgwcvKMqXhomvaarvX23IpWq4/C5W7NMwn0vnPwTtX6p7Oxvl+eleS0pxdj6PDuLutPcDqNCAAm/mu5bn7vPOz8l0Loe20nEP/rGSHA6x6YEQI6320MhseUWAHEEqACQA2F+0QIKhcFNVxs8sSKhRR9Yl0pvJa3jwfIU+UvLI8TgNe+/0r7mBAPJB5+rhRApudu583moSl3u3KkLfveNI2u/Seiq54I+eePecmR9mQFz8fDpZvnwt/zXqtJzVw0VG4uXhvC8n8V6a0/1BUpLJsWHGr2hQoo/vsY699vShbWfdzBwGs7wMjHtqa83lvXBr4cJ06/1zMy5oMKgAjGEYCCApUAhJV4MlXMgjQXGGtFxBpEHv1YFYLWd/fgPl3yhfkFGnnBuQ9v9HiCB6rWr60Cbh4+ftfEVn3pxLvtIij7bq3GzbcOz3phobn2y4HqkqC7oDB7eaRo4yYlvf+zeSRjtQlNmaSd4WDZJnv1IxSUl5cmgjO/6BInJn76v4XRcC43uboiRQz/bncuqyq/UNpT39hb/qMw8c4HvQZQ0ESeACIKkACADkToUCcqpxZFjGM5z4hAxAZO3YsTKZ173hI8wPjzK9IOxnknDlwbM8R90UXfB3bvbFIo+fIK9Q8ns5Cy79UqNG4/tfpr8b43j8WnTdJ3i2P9h+9u/nQatul8T2dnv42XVUSTiyfkwqUQ2iDQIUJ+em4QWnTNj8MI4EBEAbmGhttNA35RfCCIytQfAfLK/jFqRUXkCQEIAesjLwB1OJ4uS1e7Y37fLc4RiEAsSn80wcHQ7t94uI+AqI1bpxD3DB3a1aoACAFU/wR45WA/UPbDavXb44OeV/bvJitcPBYsWt6zd+hCZE6l115W0L+r9NMrASGA5uPNBQDq5qVxT8eZrtlLI8C+HS1W28jcfxvCODNQTOT5rS9fMlBuLLTgm0Dun464FhoCECIgBCAgIBGTWLIgXhILa1d7Lec4GwIBUPLN2S4ze7Z3C8YlqhcsGj1/bGzKY6viGCfezb0HDUQJwIk/AV7+cACq5m/d3Mv9qq2j7AfVChdOly7igeFsQ+mcdOZWVbLv6OaNsWzP2YUTXNjmI8MQrqyLAnb09On20epHF8WB47/qULDxJS+FAOm5eDX1aRd5Yvp+dTJDN1608jng7psNTs4JWSoSVgiKEKBiJMS0pApjNuJbuo7qu8zpUBBwwtPrwvT272w1KlVaObEqnYwn7Ej9W11lCx+Zjntyd87s6AUtgKqfEK8e7ENy+TfYfa4r29lQ/v0qhfPnamZdaOluHaqdXBi01UR71fqa4EZ9/8iU9SW8fbB5qKJg9QwOt93pbBSnN7FxVRw4/2ozIPGHvxRC45kbfeH5z7m4x9599ZwXS1auexho2tfuiya1ota+UXSsT6W1DqcSTomiDUZDCiFdWB5r4XQoQkrXbimEt39fe/Xy0ngslkiEFfKG//6spKYvfzhG5AVD13c3jgmAyr+LctuB7IRpS+YiO3z+RnNr2Q8riPNHgmo/NPXWCbck7LVPj2F2ndO4V0l776LNFRffvJuqnbB8MtouDYyMBP6NxJNrYkD9L5tBJDc872L7gQGkVn3ahemyVYQ0vd4eLqlZWwNc+PDSmFgrgnsE91GBidp0TQy+FQDughmRJs5DokBh+pMT4R3Y15zc8FTSwR9k/u6MQbhq4dLpEYwLLv+vLuSV/VWNutKmS9LpCJDZVX97aML3S4kz758pWZreEtxoHuzvbJtXsmhGSdOuxplovR6fV3njQnx2yYwFaVw97pVW9jRcLtm8NgpceKUFgoLHn3HwywNMlczd6sA7dmfJdMJe3HcqN+/FcuCdg50agGAcFSBiCCJPIJtnaLhZ3/jhFTVo4xYUVIZCc+rEO7Kj3S/c+GwIv2d6L73VCoLh+YvrKnRPq0oO/KYb0PGaT03THh0FQPoufXBDWP4f0sSpPfXxJZH1k5yOyw3XuxbWbkz3f3jcrZbGNkmWRCVdIbNmp3DhcLhu2eDJHXrrmihw8eUWQAqeesrBry+lK6omTiGyhw6VPVkLDL5/qH/xt8LA2we6lVGEACAJQIyAFCEhDxdMcbMSWMetrQ0aObu4rsKdMcMdO/+brkD0/E/VEePMyO2+5tPtHkAAJctnu031LLnbIani0vKpdYXEODvW3HimPQdU/KiYOHLqllvDmocKcfPA3szSJ+biRP1QyvHOj5bMnF0q7O+aX5vAmQMFc5c5o//csnltFLjy85vQRdWr1zq46ZclHeSNvL0ntuwzMeLm7ssLvgKYl0+MCGBFaYESozVgIYI8IeNq5YxY1hcEUMN3WBuvnTWzNpW98fqdgcAisei5shABjFzY0ZIxBATjVEJnfLIkXjBt1tQi4h6T7b+xoyMAwPIfFxH7boyJldDHq5yRY/+ItV+MX9merXACv6do+vxJDiRzrLI6iWP7K2asdnKvNjyxNgpcf6s3kqmYPKNOI08CGyKGt+82RV9apIFLFyo2AP3/o1EMJexmDQBHWQuAAAirIJAJ8yflDI0z1tAmrHVKtqyo8Bpf7/QR8QCZ+fSEEg107dkmIqRAkKdAinaeX1geIsaJCfzhppNnjSCPFX9TQPzuykjOy+pnFxWg/meDX1wz+spHEyZHbPm8SidQDiTXUFCRlA/3T5r+kNPzi1tb1oWBO4euDw6pos2rNMT6o/0yTWFw+z5xpn4nTshIthS4+IsOMaLjzqgPRgqCwQAkxgkICFRBdXlMC/2WlgzrTNlLdbjw22vaKAVSB5L+URnQuXMHBSSsIE8BSiH8w2ku7su1XLncNAQKAAIVf1NA/OzdDAC16VOT0L7z6n/EwT39M1fMrwDQ01RRA3Nn/9JJ8eDgwZpJj7jte3NL5oWA9jev2pwp/vgaDdN57nzv45scDGzfS4S+uDSK+z54r9v1AQeBkIzKmAUVAApAQGAZLa0pdpKh7vMd/Pcyb5rTeq3fQghQKIw+ngIGrlx3AgOBxTiCpOh5syPIC3paujImCMQpKu4atgBSWyPEyasGEEY2VCDb0jTl1qieU+1qAl2XwtPL7ODZ0UUVbtB8PTVxkhq8MVgxwwEGzvaJQXTuFIX6lpwNzZqpkLl4wwIFa1LEPUdvBeGcYBwFEAEUiDyhkBAQimRxJBgd4xb30wMtd4ZzuIcUYfzFMmD0biY1cKwvMMYaD3kkNUs+VWVH+9tu9Y5kLRCrmjQrnm0+3WFZ+o048c5pCxD8fC29S9vDw7b0yTkETP3priUrCjoPtODZqWHvwqHU0vn61t6WhVvCQOfb7RCkHl2q8dYZi8S61RoD+z4C4Sx/qBh5kvvnNuUGFg+IgKACIUKAhFIQIBQuLYnJba4PJo/2+wJAiYAQsPrrZYDxlZu7drDHBtb4ruOItSqArolb3xse9pGsqEgXJpIFCsOnT97W6X8dJ944aqkQuF+bBe/8/yUYe2JV3A6eOt8Venpx57GrgX6+Npw98bvYU8v05R3XV302BLT86hYEBVvWaLx61KLkqeUaPTuPAEoXblqYRF5w7FCXT/yeCAloAcQqRUVFsQJLFSksKVXcFASBCAAqK2CkfEpx6dwI7hv6+XUKdTQUdsQzoQy0r6AqJvrdVROKCpJhYtzNA1ck/VKS+PVhUcraSS9MRubcr0Fw5ppJXQ2X+51pj7ofXcrBPj8zMnZ4W9HnZ+nTe1pWfdYFrr3WBkHqiQ0OfnMuXV09o5To3nEUpIslG6sxbuTKiaYs/oAEQORp5lntWVGAQFSouIqPhSQwgZiAEFBNWL2k0CEeuPPydQLaVVRiQQsFqsSS1d7dSYUOgGAsHCJu7KlH2beLiFcOw6E4mx4qwsiZbUoJIlNKe+/ER4cfrWk80wPIV+ZExw5uK3upkgc/vLPycxpo2NbqWCQf2ezgZE9lVYkG0LXjOETrqmWL07gnd/XslUE8QE1LilJKAwhs4PqGJCACqCRXO3RConJjsBZg7ZML8YD4w+f3dUGgFC2FAAEHnLhhBcZJpv/O4OIC4sSeFpX+N2nKmxfDgUQqHitz0HtivwYEkHDN0r5razuP3zYAvrwglj20beJ3Ynz3aN+azxE4saM9IkF81TMOsgxDRAG3dxyHk6hesjCJB2zryYZ+IQECIqLyoMSEwsM+4QoBLQEIIZeB2qHWWrycBUpXPhnGuGB0oK/lfFcAgMR9DqAgNRuWAQgygx2Xr4W/k2Lwu0MZVfytUhXsHpucC+IzYwrSuv9SYJAn8XmfVW2ZDxqEAnlhWTI4/E7dVyG//iiz7gVAth3tT+hQycJHHQDiDelionPHqUi6du0ER3KjLCTG3T1xfEDBgiKA4wAQ6zMaHvG1KMBCicU4LkUeqV0oDd/KxE9OcxwCvScP3SGhIArjFAlXwUJK164HcLuhvjOIzvoy0L39Elny1VKV2z60plYjT3Jn3h0wFuNY+e1Cfri/g0KRJ9eXyJF9j6yF/9OLzvrnIKP/0GISNYvmlCMvGGk6N3WdRufexqmr5lCCbPPF0MYCYtzA0V1WmwCkoxWRs9aK0sqKAwNaY0AICC7GA3RcBWgVWTmzNgy07DoJIQEQIKBA5TraQqsVHyfwj02BUukNy4CPDnYoFH+5QmW3nZ7zZCXyzIXd1xSsAISktq53et44DQGw6JNVOH72Cwm0vdwS2/BJ+PuPj2LxI+UYJ81HLsbXP+SgrytaQyDbeOzqaKzuczFiXP/2U7RCx6GItQKxQkIrDdEMcgEEIISL8AAFdLSjxCn/WhnQvOsU8ggSQkBApakALXVPTwB2H++nO+P5OPDamVFI+usT1Mgbp8PzXwjBXD/V2B9Q8kBKaNaLIXtof7so5aS/ODV3q3cFsf1QsHJ9Zab+/VHI0kfLAUjrR1cHbMHatRrWiNd1q6V1YCwQFZ3yQrlGnh09u2uAStFYC0slAqUgrhuN+tlMzogFQPATQ0M+8ghANCgMl3yrAmjddZwYR4K4hwKAWlWsWwe0vN5RPHXBPAJ7j3bDpl8sVwNvnGHJisk912/3Zw1AUdZCQRV/P8U7+097VpzQphkGFQnb8YvW+Y/OcIKu397wWbpyQzK4dqqtbww6tX6jg+4zDSO5sUxWtGMDupMemx9Hnow17LqrrCGEsCDpaKh4oijUMeB5QrFCkJ/rH9Qu7FhWANEUkIXfrwS6T19x6YT0QHsvAIoCaKkIrd3ZL8ThnTNFhQVxACf2t1uT/nYZ775+Fm4ymRnwhCAYDivjW5Ho16eFxvYd9vwcmK6eX1dkB1+v9xY/Ph0StH5wdUwVT08Ptt3JQhQTa7a4uLqrPoARUoeCHKAnzpo70bS3li9pf72VuIciVMpxnHhZJNp7y/MiHLUiAnAldDJq/aGMo2B9HS8sSBZvTgHZvkEH2lWjTWeaAOaBQipFoOyJ5cCoEyIA6T90qteasu+m2fZGvcASdF1aYxiJhJDz/UBv3pho23lSWQuml66YiL79Bz0pXb26DJAr71/LMBYbzVIrMSa25lkXZ9+/qq0PUmljAEpBZTF6h4pn918YIBWRpwCtnHCsMG29jn6bKVNdhiIgF1O0NmLdmMviZLq4MJVIFGr80dCZXd0gqSCwSjvWIFL7bCkBiNff23P3SlfOSvn3Snjt7UalrbEqGtG+5xlQgSLQ078SPnSoM2wNq5ctq8i2nTs0QtjK1avTgD32QSsUBZBx0dWfd3FkZ6sSAwEphChAk9qxsEZIpSCgUlY5kWRBMhL0DHJ0xJGcFQEUF1AsADrKcdcurQnjL9x59yQAQgBoh4ERxtetLfRHh0d6Om61Z0QAln+vhKd23opEjOfltEMxVoQk8hj/bPZ4S0Cw5uElod6b9Rcy1BKg6pG1MWDktWPWwlLEAhJb+lXXvLe3j4QRkCBEKSoQoCUBKELgKLFOKF6UCAO3M5V3ezzRxoolOBcgxgn1J9aV4i9Iz579gFBAKE0EsILw1ln9ra0dfYEokGJZ9e202fFhn9ISGEuCEJJaETYwauJgBobRKU+W59rPXeolhBRRU56dB+DNd2AFAgFEIgtfcm+/fsY4OgggWgGkghYDQiutaIUKVrkqUCqULAw7QG/WzQ77RqyxgLAOJB6oe2quA4ixYmEhyFM0N7d3WlhRVCQAAyuWrOoeBgR0HKWCnJS/OLnzF42GMFBaKUVYY0FF2sCCgCA6/TOsv9A+AiHEQmtG5/zLCMxvdiCPlgJIePZ3x94+NUBNawClSKXIWM4TRwsY1rmABOgoah0qjjsKyOVGrcnljOSsWMM5APGAXrplJu1IV+/Q6Eg2FwQ5RgqSI9f6DOlqAC4gNhCxAmsFhG9JrSjGFn9h3t4D3QQ8A0VSwRojIiBFCIogvWTobODSKtAaEgRSn1jnNL9WLyBgMM6d/oNXTg1DAChQuwqQQMdyWYlGcx7DKmcUBEpp7YZjBSE6UIDyxc8Za72xsRznAMQ4iminvDLcOWCNtQAJiFCJD9IJkxBqLRJYGCsgHQd+DoC1QpXauu5/N3oAcr5Y3EMKKEJRsMoqICyBEKSCtQoCgS58tmz3xWELASyRp4q/+U9dIkIqRa1jvmethQJsNOzlCAEVBFTaDceTUZdACHBo/ZzvwxsZznE2SORRIFosoJHHcYBVtAqABcQx1moHNKKtIZVyHIVxYoKcjS587GdtgjxCAEJA4s8IFUCxgAUIEopiSMJACAEFgFN5JyCpSKWMxLMZUMEKxhFCAgTghCLRRFzTgRKxVvzMaCZjFa38P3sqI9tdLAk1AAAAAElFTkSuQmCC'), (466, 557, 143, 36, 'iVBORw0KGgoAAAANSUhEUgAAAI8AAAAkCAAAAACV0zZiAAAFcUlEQVRYCc3BW08b6R0H4N//nfFhxjbGY3OyMeBgQrwm2TTQZJM2qrR3lVbth8heVdrrva1ClAo+Ti8q7c223TYJCYgtAWMOIWFxYg7G58MMM555i7vZA6IqrxNVyvPQfXxQ6D4+KHQfHxSaxf/FqwNJu8TAQegKzUIU59xxuN2oVio8esWFc7jJmUQMHS/XK/HfACckM3SDZiHK0mvVaqViAZISmYjiHGvB7O0Pq+jIZ8rj00CGor3oBs1C0N52kUuKT6mfBEb6ZFnCOby4UmCJGcKpo/Xy5TSsr8uhyREGcTQLQUb9VT4Qi0oHG05qnAA45RyPRRh+Yhc28/FbdQoylNbKqcvOZgbjl3oI4mgWopzdLKVHUVi002NWq1mr1hrw94aHPYQftCv77mT5eXA02Fwrp0ePnykjgz4JXaAHEJZf02eGTH2BpyNv8oYjK/5qXo7PyIQfObrjby0fJCfstXI6si4N9rkJoggAPYCwQuZ43GX2P6cp7U1ODvX0qDsrytQEvueA4T/s48fxSb5amYq8jvoYxBEAegBhpexe2GHJLEvHmrUeP4O5uhn7xIPvNQqqqkoAuL3WHzFWy5NhQ/J7GUEUAaBZAAQh1Y3XKc1NT3k6fGQPqYTiWuWjCbx1tCAPxkJuwC7Bg+p2qZ+VPdGgphIEka1L9KUPYBBSzx7eCXPjH/aUfzOX+MhLL9eV6RDesnKLeuzqIND4G4J2q2XLiq9axS8vMwhyGk1Gf/D7GEFIPXt4R2tIj+yp4fraVuKGuvRi7DbhB05mXbs2AOiL38Vln9YbYM7qBptJQJBTb1igz+WgT4KQevZFWDeu7njSw7y+tB/tz7VSKfyknXVFAyBjZfPugIsxgpNdVaaHIcZulm2A7kHWVAYR9ezL0YA39ExKx+BUHzWYFbum4WcMyAVz1FjNfjrImw07om79y389BiGOXmpzgO6BfJoMEbVsfjoi87/z9IDtdV4v1eX0lIwzDg/9l4znG3GXZba98Ymd5cD1IQixi00OgO6RO+ImiKhkC78Ko/11o0/ThlD/a5mNpsP4OSPTToaNlc2YX5Zcnp6+3cXA9SEI4dbxCQfoc0/ERRBSXC/dUeuVjZP+gYFwezOjc3U40SfjR/zVdv+Uy1h+MTPkdUkEvvfU/4shiOHWoQXQF30SgSDiIFOcdIonJd/UODt5s9zSzLrUP94XYHirvGSlEtCf7t4Nw2rbnvDrJ+qNGARxvaIT/dENEC7ELdPc3ym63D3RHenqiH6w3Oy9UduuwDuWCHokdJjfvhpLBdF6nLusWIbeDt3cf+KZjkOUbTSIHgIgXKi9n9+vOp5gMtH+xkj17Wbays1heyOrA+qV0R6JADv31Lo1ztD45rBHUTxutxIrPnbNjECUwy3QQwCEC5kLeycsnErIqP2zFjBLpP56UEZje9UCEEqNKXAaXzVi1waBxle132vo4G8e0c0xiHIA0EMAhAvx1pIej6syUFjQBzwnwbGABHCzelRtGpZvMoFv94/sm0kFqP7Z/p2GDp574ty6BFEOAPoTThEuxGvc4yUA3y23U2Nc9jB02KZtOw5TvMgstn13owz20V9cn2kAd0AvF+1PkhDlAKA5dGk1Qx9fwXmlpVziuga0tp95PwsB5sELXi/Jd5LoBs2hSytZfJzCefbh8mTcC+jbi+pve4F2aWvHhPd2Et2gOXTpYKM2kcJ/4exFVAbYxbX27QAAu7q121RujaMbNIduHRyHYvgf7Hol6sYpbmzl5XQU3aA5dM0Bg6CC2etDN2geHxSaxzshnOJ4H4QOjjNoHu+EcIrjfRA6OM6gebwTwimO90Ho4DiD5vFOCKc43gehg+OMfwNcIE7q1IzZPQAAAABJRU5ErkJggg=='), (694, 557, 142, 36, 'iVBORw0KGgoAAAANSUhEUgAAAI4AAAAkCAAAAAB6EV1cAAAFd0lEQVRYCc3BW2xTdRwH8O/vnF7Wdr1uXUfXdcAGuwIblyGMS+Ui4pAYg8YYNTEkRjHxyRcfNNFoYmLigxofSIxGHzSAIpjtKHIJuDFwDAZDtrrVMVi7Ybtu9Kyn7dpz/lZAomLCOYsP+3xIwFxCAuYSEjAr7ExBhZ3H/40EzIq0dyawzIh7SL0DzFqzwIrZIQGzEjrAbV0GEP5FnjgwklryYBXAZJ6gFQmYlR86Wlqs8owJ/8ZmDl/wb1oM5PrnWzhoRAJmgSU/Zls8oX7pgYZCDv/E0r8pLoRHhuPFm2tM0IYEqMfEsbEbqcpmY1bolO12vTjmqGgt4nCbOOLwIZeYiI9GpQxMhmHZUbOqgoMWJECddPxGPDYpTcvm2mZn8Btdg9sSvxD2bVlUQLjtXKSAmxJTaYPZYrbbDOK+LL9iQzlBC2oHCCpkhi9GpyPuGrfVYY0dG97a5Jw5f8qxsY4n3JY4CGciZrK5bFarxWJM//ytp6bWb4ZaRACoHSCooMSuJsa7q3eU8dLQmf6GVjc32Dm5bH6ZkXBb14++Zfqk0+nUE8ukeHTGFy528FCNCAC1g6CSePzE+gddymhX0POQTxY7+4rKxXLXPBfyWOaT0MqNZQDLTScTkwlLlVRk56ABEQBqB0EdFvty7IVyXTb8y3RlaWbqWihp1emDth3NyFMmvx5vbrZJ6czN8PVwSlfa0gRtKBdnRdQGDurkru6t2WUhomjnJWOS0q6mRmf0vdzzy3GLFHTMS14ZGEvkmL3c7y1zQRt5fJyV0iE9QZ14x0/P1kwYbTqx59CK5b7DV1palfg78svVuEu6fJTzj4qrHiiBFgQgFxmbhoX2evQENZTgvszm8FW5pKIsvT8QKGwfqGwymt/EnircxbIZ6I6cq9/ghQZEQO73YQkAvVbl1kONyKkzurVFXHe4fu3k/sBC6cIIZy176F16qQp3DfV5FnqOnWpYX5qOxmwVeqhCBGViUGIA6FV3pQUq3Dx3cpp/xpdsu7Zm7cDB7frY8LSvzl3ydm7PItx1vt28buVPJ2xlSEhp8xMlHNQgQi54Q0YevVFn5XB/Um+X6B182Td2eCZQ2S08Xprt+X3JGmJvpfZU4y+5098VP+U/fVRxFfAFJstqOwc1iMDSvyRkALSvkHB/0uXTU7XzvttdGfq+eLOx49QzC+STQyXlzP+Z+GId/hI92dO0iztzxFHnMZkLTEYOqhABTLqcAEBtHO5P6uucrF2V/Hyb+1p/ZUA5evHZ9GRw3GCzNR5K7F6KO5Te46nAGl3Xkfr1HmjFxJEYikmACuPHor7lZf2fziedyVuHg+HnLonRVOXKosIPJp5bgTtix7vtDdVFFzuWbnBDM5YYV7wkQI0seC7dfyDQ6OLBBr7gXjdQ26XG7Ui9H326GbewzImzXNFE2q+MrFlXDM1IkWAmAaqJPX6/DpC6vy1/RYcDl1a3IvXB2JNrcUv26NlUy8M3u7qSrHHjAh5aEQEgAaqxGR1HwMjxgeW7+OxXfet2IvVh5LEA8uSrJ0Pp1QE3y4id5yWLd9GCeSZoQgSABGiU7W7jHl3JifuDLTuR+ijyyFbkDZ4OF9Qv8fCAkhjtGUybCowme6HV6nA5dFCFkEcCNBo8ccW720XZi73O+ojUmdzWirypaNbosurwp5nYUF8oC95g0BuMRrOjug5qkQBtIh29fHMrB4gRhc6GptjWnbiHOPprMCIjjwx276qlUIsEaMHC3Zfl2vVe5CksOdD7m7TpMdxLmRq6PpmB3miy2JxeF9QiAVqw/ivJ0lo/7shGzl1vDOC/sJmoREZzoZGgAQnQhMnE42+UkLUU/x8SMJeQgLmEBMwlJGAuIQFzyR/5UDwo6cMYjAAAAABJRU5ErkJggg=='), (1197, 214, 35, 105, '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'))


def preview_state(image):
    if getattr(image, 'shape', ()) != (720, 1280, 3):
        return 'none'
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    matches = []
    for x, y, width, height, encoded in ANCHORS:
        template = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_GRAYSCALE)
        actual = gray[y:y+height, x:x+width]
        score = float(cv2.matchTemplate(actual, template, cv2.TM_CCOEFF_NORMED)[0, 0])
        error = float(np.abs(actual.astype(np.int16)-template.astype(np.int16)).mean())
        matches.append(np.isfinite(score) and score >= .85 and error <= 22)
    if len(matches) == 4 and all(matches):
        return 'full'
    if len(matches) == 4 and (matches[0] or (matches[1] and matches[2])):
        return 'partial'
    return 'none'


def _mail_background_visible(image):
    if getattr(image, 'shape', ()) != (720, 1280, 3):
        return False
    x, y, width, height, encoded = ANCHORS[3]
    template = cv2.imdecode(np.frombuffer(base64.b64decode(encoded), np.uint8), cv2.IMREAD_GRAYSCALE)
    actual = cv2.cvtColor(image[y:y+height,x:x+width], cv2.COLOR_RGB2GRAY)
    score = float(cv2.matchTemplate(actual, template, cv2.TM_CCOEFF_NORMED)[0,0])
    error = float(np.abs(actual.astype(np.int16)-template.astype(np.int16)).mean())
    return np.isfinite(score) and score >= .85 and error <= 22


def confirmation_kind(task):
    image = getattr(task.device, 'image', None)
    if enable_prompt_cancel_roi(image) is not None:
        return 'none'
    kind = preview_state(image)
    if kind != 'none':
        return kind
    if not task.appear(task.I_HARVEST_MAIL_CONFIRM):
        return 'none'
    return 'legacy' if _mail_background_visible(task.device.image) else 'partial'


def confirmation_visible(task):
    return confirmation_kind(task) != 'none'


def assert_no_pending(task):
    if getattr(task.device, '_mail_preview_confirm_pending', None) is not None:
        raise TaskRecoveryFailed('Mail confirmation result is uncertain; refusing another request')


def _scope(task, device):
    guard = getattr(device, '_task_flow_guard', None)
    if (task.device is not device or guard is None
            or getattr(guard, 'task', None) is not task
            or getattr(guard, 'device', None) is not device
            or getattr(guard, '_entered', False) is not True
            or getattr(guard, 'command', None) != 'DailyTrifles'
            or getattr(device, '_handling_invitation', False)
            or getattr(device, '_await_recovery_frame', False)):
        raise TaskRecoveryFailed('Mail confirmation ownership is unavailable')
    return (id(guard), guard, getattr(device, '_escape_generation', 0),
            getattr(device, '_accepted_invitation_generation', 0), date.today())


_ENABLE_PROMPT_OCR = None
_SHOWCASE_OCR = None
_SHOWCASE_CLOSE_RULE = None
_ENABLE_PROMPT_KEYWORDS = ('立即启用', '是否启用', '是否使用', '立即使用', '是否更换')
_SHOWCASE_KEYWORDS = ('头像框', '结界皮肤', '庭院皮肤', '主题', '姿度', '幕间', '名染', '点触', '播报', '皮肤')
_MAX_POST_CLAIM_OVERLAYS = 8


def _enable_prompt_prefilter(image) -> bool:
    """Fast RGB gate (<0.1ms) for centered modal with red 取消 + gold 确定 buttons."""
    if not isinstance(image, np.ndarray) or getattr(image, 'shape', ()) != (720, 1280, 3):
        return False
    left = image[415:460, 450:600].mean(axis=(0, 1))
    right = image[415:460, 680:830].mean(axis=(0, 1))
    return (
        float(left[0]) >= 150.0
        and float(left[0] - left[1]) >= 55.0
        and float(left[0] - left[2]) >= 65.0
        and float(right[0]) >= 150.0
        and float(right[0] - right[2]) >= 75.0
        and float(right[1] - right[2]) >= 40.0
    )


def enable_prompt_cancel_roi(image):
    """Detect '是否立即启用"..."？' modal after mail reward claim and return 取消 ROI."""
    global _ENABLE_PROMPT_OCR
    if not _enable_prompt_prefilter(image):
        return None
    if _ENABLE_PROMPT_OCR is None:
        from module.ocr.base_ocr import BaseCor
        _ENABLE_PROMPT_OCR = BaseCor(
            roi=(350, 230, 580, 250),
            area=(350, 230, 580, 250),
            mode='Full',
            method='Default',
            keyword='',
            name='mail_enable_modal',
        )
    try:
        hits = _ENABLE_PROMPT_OCR.detect_and_ocr(image)
    except Exception:
        return None
    rx, ry = _ENABLE_PROMPT_OCR.roi[0], _ENABLE_PROMPT_OCR.roi[1]
    has_prompt = False
    cancel_box = None
    has_confirm = False
    for r in hits:
        text = (r.ocr_text or '').strip()
        xs = [p[0] for p in r.box]
        ys = [p[1] for p in r.box]
        x1, y1, x2, y2 = int(min(xs) + rx), int(min(ys) + ry), int(max(xs) + rx), int(max(ys) + ry)
        if any(k in text for k in _ENABLE_PROMPT_KEYWORDS):
            has_prompt = True
        if text == '取消' and x1 >= 420 and x2 <= 630 and y1 >= 390 and y2 <= 480:
            cancel_box = (x1, y1, max(16, x2 - x1), max(16, y2 - y1))
        if text == '确定' and x1 >= 640 and x2 <= 860 and y1 >= 390 and y2 <= 480:
            has_confirm = True
    if has_prompt and cancel_box is not None and has_confirm:
        return cancel_box
    return None


def showcase_close_roi(task, image):
    """Detect full-screen avatar-frame / skin / theme showcase after mail claim.

    Gated strictly on top-right close X (y <= 95, well above the mailbox X at y=94)
    while mailbox controls are absent, then verified by bottom-left '获得...头像框/皮肤/主题' OCR.
    """
    global _SHOWCASE_OCR, _SHOWCASE_CLOSE_RULE
    if not isinstance(image, np.ndarray) or getattr(image, 'shape', ()) != (720, 1280, 3):
        return None
    if task.appear(task.I_READ_ALL_MAIL) or task.appear(task.I_HARVEST_MAIL_ALL):
        return None
    if task.appear(task.I_UI_REWARD, threshold=.6):
        return None
    if _SHOWCASE_CLOSE_RULE is None:
        from tasks.GlobalGame.assets import GlobalGameAssets
        rule = copy(GlobalGameAssets.I_UI_BACK_RED)
        rule.roi_back = (1160, 10, 115, 85)
        _SHOWCASE_CLOSE_RULE = rule
    close_rule = copy(_SHOWCASE_CLOSE_RULE)
    if not close_rule.match(image):
        return None
    rx, ry, rw, rh = [int(v) for v in close_rule.roi_front]
    if rx < 1160 or ry > 75:
        return None
    if _SHOWCASE_OCR is None:
        from module.ocr.base_ocr import BaseCor
        _SHOWCASE_OCR = BaseCor(
            roi=(20, 530, 420, 90),
            area=(20, 530, 420, 90),
            mode='Full',
            method='Default',
            keyword='',
            name='mail_showcase',
        )
    try:
        hits = _SHOWCASE_OCR.detect_and_ocr(image)
    except Exception:
        return None
    if any('获得' in (r.ocr_text or '') and any(k in (r.ocr_text or '') for k in _SHOWCASE_KEYWORDS) for r in hits):
        return (rx, ry, rw, rh)
    return None


def wanhua_overlay_roi(image):
    """Detect the 2026 万华牌 pack-opening overlay after claiming mail rewards."""
    from tasks.DailyTrifles.courtyard_claim import _wanhua_popup
    res = _wanhua_popup(image)
    if res is None:
        return None
    kind, pos = res
    if kind == 'wanhua_open' and pos is not None:
        cx, cy = int(pos[0]), int(pos[1])
        return ('wanhua_open', (max(0, cx - 24), max(0, cy - 11), 48, 22), 'MAIL_WANHUA_OPEN_CLOSE')
    if kind == 'wanhua_result' and pos is not None:
        cx, cy = int(pos[0]), int(pos[1])
        return ('wanhua_result', (max(0, cx - 12), max(0, cy - 12), 24, 24), 'MAIL_WANHUA_RESULT_CLOSE')
    if kind == 'wanhua_result_wait':
        return ('wanhua_result_wait', None, None)
    return None


def _post_claim_overlay(task):
    """Identify an active post-claim mail overlay: (kind, roi, control_name) or None."""
    img = getattr(task.device, 'image', None)
    cancel_roi = enable_prompt_cancel_roi(img)
    if cancel_roi is not None:
        return ('enable_prompt', cancel_roi, 'MAIL_ENABLE_PROMPT_CANCEL')
    illus = illustration_state(img)
    if illus == 'partial':
        return ('illustration_partial', None, None)
    if illus == 'full':
        return ('illustration', ILLUSTRATION_SAFE_ROI, 'MAIL_ILLUSTRATION_DISMISS_ONCE')
    if task.appear(task.I_UI_REWARD, threshold=.6):
        return ('reward', tuple(task.C_UI_REWARD.roi_front), None)
    wanhua = wanhua_overlay_roi(img)
    if wanhua is not None:
        return wanhua
    sc_roi = showcase_close_roi(task, img)
    if sc_roi is not None:
        return ('showcase', sc_roi, 'MAIL_SHOWCASE_CLOSE')
    return None


def _drained(task):
    img = getattr(task.device, 'image', None)
    return (illustration_state(img) == 'none'
            and enable_prompt_cancel_roi(img) is None
            and wanhua_overlay_roi(img) is None
            and showcase_close_roi(task, img) is None
            and not confirmation_visible(task)
            and not task.appear(task.I_UI_REWARD, threshold=.6)
            and task.appear(task.I_READ_ALL_MAIL)
            and not task.appear(task.I_HARVEST_MAIL_ALL))


def _frame_visibly_changed(before_pixels, current_image) -> bool:
    if not isinstance(before_pixels, np.ndarray) or not isinstance(current_image, np.ndarray):
        return False
    if before_pixels.shape != current_image.shape:
        return False
    return float(np.abs(current_image.astype(np.int16) - before_pixels.astype(np.int16)).mean()) >= 12.0


def confirm_mail_once(task):
    """Confirm only a positive mail preview; unknown input is never replayed."""
    assert_no_pending(task)
    kind = confirmation_kind(task)
    if kind == 'none':
        return False
    if kind == 'partial':
        raise TaskRecoveryFailed('Mail claim preview identity is incomplete')
    device = task.device
    scope = _scope(task, device)
    transaction_deadline = monotonic() + device.performance.timeout(45)

    def owned():
        if _scope(task, device) != scope:
            raise TaskRecoveryFailed('Mail confirmation owner changed')
        return True

    seen = {getattr(device, 'image_frame_id', None)}
    source_deadline = monotonic() + device.performance.timeout(12)
    stable = 0
    frame = None
    image = None
    while stable < 2:
        if monotonic() >= source_deadline:
            raise TaskRecoveryFailed('Mail confirmation source observation timed out')
        task.screenshot()
        frame, image = device.image_frame_id, device.image
        owned()
        if frame is None or frame in seen or device.image_frame_id != frame or device.image is not image:
            raise TaskRecoveryFailed('Mail confirmation needs two fresh stable preview frames')
        seen.add(frame)
        cur_kind = confirmation_kind(task)
        if cur_kind == kind:
            stable += 1
        elif cur_kind in ('full', 'legacy'):
            kind = cur_kind
            stable = 1
        else:
            raise TaskRecoveryFailed('Mail confirmation needs two fresh stable preview frames')
        owned()
    observed = monotonic()
    token = object()
    device._mail_preview_confirm_pending = token
    source_pixels = image.copy()

    def guard(point):
        owned()
        return (getattr(device, '_mail_preview_confirm_pending', None) is token
                and device.image_frame_id == frame and device.image is image
                and np.array_equal(device.image, source_pixels)
                and monotonic()-observed < device.performance.timeout(5)
                and 724 <= point[0] < 800 and 559 <= point[1] < 591
                and confirmation_kind(task) == kind and owned()
                and device.image_frame_id == frame and device.image is image
                and monotonic()-observed < device.performance.timeout(5))

    control = RuleClick((724,559,76,32),(724,559,76,32), name='MAIL_PREVIEW_CONFIRM_ONCE')
    receipt = task.click_result(control, before_dispatch=guard, prepare_confirmation=False)
    if receipt.status != ActionStatus.DISPATCHED:
        if receipt.status == ActionStatus.BLOCKED and owned():
            if getattr(device, '_mail_preview_confirm_pending', None) is token:
                device._mail_preview_confirm_pending = None
        raise TaskRecoveryFailed('Mail confirmation input was not safely dispatched')

    def confirm_destination():
        owned()
        current_frame, current_image = device.image_frame_id, device.image
        if confirmation_visible(task):
            return False
        ov = _post_claim_overlay(task)
        reached = _drained(task) or (ov is not None and ov[0] not in ('illustration_partial', 'wanhua_result_wait'))
        owned()
        return reached and device.image_frame_id == current_frame and device.image is current_image

    task.verify_action_result(receipt, confirm_destination, [control],
                              evidence='Mail confirmation reached post-claim overlay or drained mailbox', timeout=12)

    # Drain bounded post-claim overlays in any order (avatar-frame/skin showcase,
    # 获得奖励, 获得插画, 是否立即启用 modal), never replaying MAIL_PREVIEW_CONFIRM_ONCE.
    for _ in range(_MAX_POST_CLAIM_OVERLAYS):
        owned()
        if monotonic() >= transaction_deadline:
            break
        if _drained(task):
            break
        ov = _post_claim_overlay(task)
        if ov is None or ov[0] == 'wanhua_result_wait':
            wait_sec = 5 if (ov is not None and ov[0] == 'wanhua_result_wait') else 3
            wait_until = min(transaction_deadline, monotonic() + device.performance.timeout(wait_sec))
            while monotonic() < wait_until:
                task.screenshot()
                owned()
                if _drained(task):
                    break
                ov = _post_claim_overlay(task)
                if ov is not None and ov[0] != 'wanhua_result_wait':
                    break
                if isinstance(device.image, np.ndarray):
                    sleep(0.25)
            if _drained(task) or ov is None:
                break
        ov_kind, ov_roi, ov_ctrl_name = ov
        if ov_kind == 'illustration_partial':
            raise TaskRecoveryFailed('Mail illustration identity is incomplete')
        if ov_kind == 'wanhua_result_wait':
            ov_roi = (1173, 52, 24, 24)
            ov_ctrl_name = 'MAIL_WANHUA_RESULT_CLOSE'

        task.screenshot()
        owned()
        src_frame, src_image = device.image_frame_id, device.image
        src_pixels, src_at = src_image.copy(), monotonic()
        cur_ov = _post_claim_overlay(task)
        if confirmation_visible(task) or cur_ov is None or cur_ov[0] != ov_kind:
            if _drained(task):
                break
            continue
        if cur_ov[1] is not None:
            ov_roi = cur_ov[1]
        ox, oy, ow, oh = ov_roi

        def overlay_guard(point, _kind=ov_kind, _frame=src_frame, _image=src_image,
                          _pixels=src_pixels, _at=src_at, _box=(ox, oy, ow, oh)):
            owned()
            bx, by, bw, bh = _box
            chk = _post_claim_overlay(task)
            return (getattr(device, '_mail_preview_confirm_pending', None) is token
                    and bx <= point[0] < bx + bw and by <= point[1] < by + bh
                    and device.image_frame_id == _frame and device.image is _image
                    and np.array_equal(device.image, _pixels)
                    and monotonic() - _at < device.performance.timeout(5)
                    and not confirmation_visible(task)
                    and chk is not None and chk[0] == _kind and owned()
                    and device.image_frame_id == _frame and device.image is _image
                    and monotonic() - _at < device.performance.timeout(5))

        if ov_kind == 'reward':
            ov_control = task.C_UI_REWARD
            controls_to_confirm = [task.C_UI_REWARD, task.I_UI_REWARD]
        else:
            ov_control = RuleClick(ov_roi, ov_roi, name=ov_ctrl_name)
            controls_to_confirm = [ov_control]

        logger.info(f'Dismissing mail post-claim overlay: {ov_kind} @ {ov_roi}')
        ov_receipt = task.click_result(ov_control, before_dispatch=overlay_guard, prepare_confirmation=False)
        if ov_receipt.status != ActionStatus.DISPATCHED:
            raise TaskRecoveryFailed(f'Mail overlay ({ov_kind}) dismiss was not safely dispatched')

        def overlay_destination(_prev_kind=ov_kind, _prev_pixels=src_pixels):
            owned()
            c_frame, c_image = device.image_frame_id, device.image
            if confirmation_visible(task):
                return False
            if _drained(task):
                reached = True
            else:
                nxt = _post_claim_overlay(task)
                if nxt is None or nxt[0] in ('illustration_partial', 'wanhua_result_wait'):
                    reached = False
                elif nxt[0] != _prev_kind:
                    reached = True
                else:
                    reached = _frame_visibly_changed(_prev_pixels, c_image)
            owned()
            return reached and device.image_frame_id == c_frame and device.image is c_image

        task.verify_action_result(
            ov_receipt,
            overlay_destination,
            controls_to_confirm,
            evidence=f'Mail overlay ({ov_kind}) closed to next overlay or drained mailbox',
            timeout=12,
        )

    owned()
    final_frame, final_image = device.image_frame_id, device.image
    if (not _drained(task) or getattr(device, '_mail_preview_confirm_pending', None) is not token
            or device.image_frame_id != final_frame or device.image is not final_image
            or monotonic() >= transaction_deadline):
        raise TaskRecoveryFailed('Mail confirmation has no verified drained mailbox')
    owned()
    device._mail_preview_confirm_pending = None
    return True
