use rustial::{FlyToOptions, GeoCoord, MapState};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlyToDestination {
    pub name: &'static str,
    pub lat: f64,
    pub lon: f64,
    pub zoom: f64,
    pub bearing_degrees: f64,
    pub pitch_degrees: f64,
}

pub const WORLD_FLYTO_DESTINATIONS: &[FlyToDestination] = &[
    FlyToDestination {
        name: "Paris",
        lat: 48.8566,
        lon: 2.3522,
        zoom: 14.0,
        bearing_degrees: 0.0,
        pitch_degrees: 45.0,
    },
    FlyToDestination {
        name: "New York",
        lat: 40.7128,
        lon: -74.0060,
        zoom: 13.0,
        bearing_degrees: -30.0,
        pitch_degrees: 90.0,
    },
    FlyToDestination {
        name: "Tokyo",
        lat: 35.6762,
        lon: 139.6503,
        zoom: 14.0,
        bearing_degrees: 60.0,
        pitch_degrees: 55.0,
    },
    FlyToDestination {
        name: "Cape Town",
        lat: -33.9249,
        lon: 18.4241,
        zoom: 12.0,
        bearing_degrees: 0.0,
        pitch_degrees: 90.0,
    },
    FlyToDestination {
        name: "Sydney",
        lat: -33.8688,
        lon: 151.2093,
        zoom: 13.0,
        bearing_degrees: 45.0,
        pitch_degrees: 50.0,
    },
    FlyToDestination {
        name: "London",
        lat: 51.5074,
        lon: -0.1278,
        zoom: 12.0,
        bearing_degrees: 0.0,
        pitch_degrees: 120.0,
    },
];

pub const ALPINE_TERRAIN_DESTINATIONS: &[FlyToDestination] = &[
    FlyToDestination {
        name: "Lake Geneva approach",
        lat: 46.4312,
        lon: 6.9107,
        zoom: 12.5,
        bearing_degrees: 105.0,
        pitch_degrees: 58.0,
    },
    FlyToDestination {
        name: "Mont Blanc massif",
        lat: 45.8326,
        lon: 6.8652,
        zoom: 13.5,
        bearing_degrees: 135.0,
        pitch_degrees: 65.0,
    },
    FlyToDestination {
        name: "Matterhorn ridge",
        lat: 45.9763,
        lon: 7.6586,
        zoom: 14.0,
        bearing_degrees: 35.0,
        pitch_degrees: 68.0,
    },
    FlyToDestination {
        name: "Jungfrau and Eiger",
        lat: 46.5775,
        lon: 7.9766,
        zoom: 13.8,
        bearing_degrees: -55.0,
        pitch_degrees: 66.0,
    },
    FlyToDestination {
        name: "St. Moritz valley",
        lat: 46.4970,
        lon: 9.8390,
        zoom: 13.2,
        bearing_degrees: 95.0,
        pitch_degrees: 62.0,
    },
    FlyToDestination {
        name: "Dolomites sawtooth",
        lat: 46.5085,
        lon: 11.7570,
        zoom: 13.6,
        bearing_degrees: -120.0,
        pitch_degrees: 67.0,
    },
    FlyToDestination {
        name: "Grossglockner pass",
        lat: 47.0745,
        lon: 12.7536,
        zoom: 13.4,
        bearing_degrees: 150.0,
        pitch_degrees: 64.0,
    },
];

pub const TERRAIN_CITY_DESTINATIONS: &[FlyToDestination] = &[
    FlyToDestination {
        name: "Paris",
        lat: 48.8566,
        lon: 2.3522,
        zoom: 19.0,
        bearing_degrees: 0.0,
        pitch_degrees: 35.0,
    },
    FlyToDestination {
        name: "New York",
        lat: 40.7128,
        lon: -74.0060,
        zoom: 18.0,
        bearing_degrees: -30.0,
        pitch_degrees: 50.0,
    },
    FlyToDestination {
        name: "Tokyo",
        lat: 35.6762,
        lon: 139.6503,
        zoom: 18.0,
        bearing_degrees: 60.0,
        pitch_degrees: 55.0,
    },
    FlyToDestination {
        name: "Cape Town",
        lat: -33.9249,
        lon: 18.4241,
        zoom: 18.0,
        bearing_degrees: -80.0,
        pitch_degrees: 40.0,
    },
    FlyToDestination {
        name: "Sydney",
        lat: -33.8688,
        lon: 151.2093,
        zoom: 18.0,
        bearing_degrees: 45.0,
        pitch_degrees: 50.0,
    },
    FlyToDestination {
        name: "London",
        lat: 51.5074,
        lon: -0.1278,
        zoom: 18.0,
        bearing_degrees: 50.0,
        pitch_degrees: 40.0,
    },
];

pub const CHAMONIX_TERRAIN_DESTINATIONS: &[FlyToDestination] = &[
    FlyToDestination {
        name: "Col de Balme",
        lat: 46.027,
        lon: 6.975,
        zoom: 13.0,
        bearing_degrees: 200.0,
        pitch_degrees: 50.0,
    },
    FlyToDestination {
        name: "Argentiere",
        lat: 45.979,
        lon: 6.928,
        zoom: 13.5,
        bearing_degrees: 210.0,
        pitch_degrees: 45.0,
    },
    FlyToDestination {
        name: "Les Praz",
        lat: 45.940,
        lon: 6.890,
        zoom: 13.5,
        bearing_degrees: 150.0,
        pitch_degrees: 55.0,
    },
    FlyToDestination {
        name: "Chamonix",
        lat: 45.924,
        lon: 6.869,
        zoom: 14.0,
        bearing_degrees: 190.0,
        pitch_degrees: 50.0,
    },
    FlyToDestination {
        name: "Aiguille du Midi",
        lat: 45.910,
        lon: 6.860,
        zoom: 13.5,
        bearing_degrees: 90.0,
        pitch_degrees: 55.0,
    },
    FlyToDestination {
        name: "Glacier des Bossons",
        lat: 45.900,
        lon: 6.859,
        zoom: 13.5,
        bearing_degrees: 130.0,
        pitch_degrees: 50.0,
    },
    FlyToDestination {
        name: "Les Houches",
        lat: 45.891,
        lon: 6.798,
        zoom: 13.0,
        bearing_degrees: 220.0,
        pitch_degrees: 45.0,
    },
    FlyToDestination {
        name: "Servoz",
        lat: 45.875,
        lon: 6.760,
        zoom: 12.5,
        bearing_degrees: 240.0,
        pitch_degrees: 40.0,
    },
    FlyToDestination {
        name: "Valley Panoramic",
        lat: 45.860,
        lon: 6.740,
        zoom: 12.0,
        bearing_degrees: 30.0,
        pitch_degrees: 50.0,
    },
];

pub fn fly_to_options(destination: &FlyToDestination) -> FlyToOptions {
    FlyToOptions {
        center: Some(GeoCoord::from_lat_lon(destination.lat, destination.lon)),
        zoom: Some(destination.zoom),
        bearing: Some(destination.bearing_degrees.to_radians()),
        pitch: Some(destination.pitch_degrees.to_radians()),
        ..FlyToOptions::default()
    }
}

pub fn start_fly_to_destination(map: &mut MapState, destination: &FlyToDestination) {
    map.fly_to(fly_to_options(destination));
}
