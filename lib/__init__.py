from .short_term_model import VideoModel as VideoModel_pvtv2

try:
	from .long_term_model import VideoModel as VideoModel_long_term
except ModuleNotFoundError:
	VideoModel_long_term = None